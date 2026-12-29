"""用 Edge 或 Chromium 无头检查工作台。每个视口使用单独临时目录和模拟 HTTP/SSE。"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import tempfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from queue import Empty, Queue
from threading import Thread

ROOT = Path(__file__).resolve().parent.parent
EDGE = Path(os.environ.get("ProgramFiles(x86)", "")) / "Microsoft/Edge/Application/msedge.exe"

# 仅向测试副本注入固定响应，页面仍通过真实登录表单、fetch 与 ReadableStream 消费事件。
MOCK = r"""
<script>
window.addEventListener("error", e => parent.postMessage({error:e.message, line:e.lineno}, "*"));
window.fetch = async function (url, options) {
  if (url === "/health") return Response.json({status:"ok", agent_ready:true});
  if (url === "/api/auth/login") {
    return Response.json({access_token:"fixture", username:"员工", role:"employee", dept_id:"测试"});
  }
  if (url !== "/api/chat") throw new Error("未预设的请求");
  const question = JSON.parse(options.body).question;
  const info = {is_relevant:"YES", citation_status:"mapped", citations:[{
    index:1, filename:"借阅说明.pdf", page_start:1, page_end:2, quote_matched:true,
    excerpt:"每次可借 3 册。", excerpts:["每次可借 3 册。","借期 12 天。"]
  }]};
  let answer = "可借 3 册 [1]，借期 12 天 [1]。\n\n依据：\n[1] 每次可借 3 册。\n[1] 借期 12 天。";
  if (question === "无效编号") {
    answer = "缺少来源 [9]。";
    Object.assign(info, {citation_status:"invalid", citations:[], invalid_citations:[9]});
  } else if (question === "模型超时") {
    answer = "本轮处理超时。\n[1] 检索片段";
    Object.assign(info, {timed_out:true, citation_status:"none", citations:[]});
  } else if (question === "退回关键词") {
    info.citations[0].quote_matched = false;
    info.retrieval_runs = [{failed_routes:["vector"]}];
  }
  const frames = [["status",{node:"retrieve"}],["answer",{delta:answer.slice(0,3)}],
    ["answer",{delta:answer.slice(3)}],["done",info]];
  const bytes = new TextEncoder().encode(frames.map(([name, data]) =>
    "event: " + name + "\r\ndata: " + JSON.stringify(data) + "\r\n\r\n").join(""));
  return new Response(new ReadableStream({start(controller) {
    for (let i=0;i<bytes.length;i+=7) controller.enqueue(bytes.slice(i,i+7));
    controller.close();
  }}), {headers:{"Content-Type":"text/event-stream"}});
};
</script>
"""
CHECKS = r"""
<script>
window.addEventListener("load", async () => {
  const id = s => document.getElementById(s);
  const pause = () => new Promise(resolve => setTimeout(resolve, 25));
  let tests = 0;
  const check = (v, message) => { if (!v) throw Error(message); tests++; };
  const ask = async q => {
    const input = id("questionInput");
    input.value = q;
    input.dispatchEvent(new Event("input",{bubbles:true}));
    id("sendBtn").click();
    await pause();
    return id("messages").lastElementChild;
  };
  try {
    await pause();
    check(id("appShell").inert, "登录前锁定工作台");
    id("loginSubmit").click();
    check(id("loginError").innerText.includes("密码"), "空登录校验");
    id("loginUsername").value = "fixture";
    id("loginPassword").value = "example";
    id("loginSubmit").click();
    await pause();
    check(!id("appShell").inert, "登录后进入工作台");
    check(id("deptSelect").disabled && id("docsBtn").classList.contains("hidden"), "员工权限");
    const theme = id("themeToggle");
    const old = theme.getAttribute("aria-pressed");
    theme.click();
    check(theme.getAttribute("aria-pressed") !== old, "切换主题");
    const row = await ask("借阅说明");
    const panel = row.querySelector("details.source-panel");
    const marker = row.querySelector("sup[role=button]");
    check(panel && marker && !panel.open, "引用面板初始折叠");
    check(!row.querySelector(".md-body").innerText.includes("依据："), "正文不重复引文");
    marker.click();
    check(panel.open && panel.querySelectorAll("article p").length===2, "展开同编号的两段原文");
    check(panel.innerText.includes("第 1–2 页") && panel.innerText.includes("借期 12 天。"), "页码及中文流解码");
    panel.open = false;
    marker.dispatchEvent(new KeyboardEvent("keydown",{key:"Enter",bubbles:true}));
    check(panel.open && document.activeElement.tagName==="ARTICLE", "键盘访问引用");
    const invalid = await ask("无效编号");
    check(invalid.querySelector(".unmapped") && invalid.querySelector(".source-warning"), "无效引用有提示");
    const timeout = await ask("模型超时");
    check(timeout.innerText.includes("超时") && !timeout.querySelector("sup"), "超时节选不冒充引用");
    const degraded = await ask("退回关键词");
    check(degraded.innerText.includes("仅按关键词") && degraded.innerText.includes("未能逐字"), "降级和原文提示");
    check(document.documentElement.scrollWidth <= innerWidth && id("messages").scrollWidth <= id("messages").clientWidth+1,
          "页面或消息横向溢出");
    check(id("sendBtn").getBoundingClientRect().right <= innerWidth, "发送按钮在视口内");
    if (innerWidth < 500) {
      id("toolsToggle").click();
      check(id("toolsToggle").getAttribute("aria-expanded")==="true", "手机展开工具");
      document.dispatchEvent(new KeyboardEvent("keydown",{key:"Escape",bubbles:true}));
      check(id("toolsToggle").getAttribute("aria-expanded")==="false", "手机关闭工具");
    }
    id("newChatBtn").click();
    check(id("messages").childElementCount === 0, "开启新对话");
    parent.postMessage({passed:tests,width:innerWidth}, "*");
  } catch (error) {
    parent.postMessage({error:error.message,passed:tests,width:innerWidth}, "*");
  }
});
</script>
"""


def run(browser: str, width: int, height: int) -> None:
    source = (ROOT / "index.html").read_text(encoding="utf-8")
    fixture = source.replace("</head>", MOCK + "</head>").replace("</body>", CHECKS + "</body>")
    with tempfile.TemporaryDirectory(prefix="rag-ui-", ignore_cleanup_errors=True) as folder:
        root = Path(folder)
        shell = (
            '<!doctype html><meta charset="utf-8">'
            '<script>onmessage=e=>fetch("/result",{method:"POST",body:JSON.stringify(e.data)});</script>'
            f'<iframe width="{width}" height="{height}" src="page.html"></iframe>'
        )
        results: Queue = Queue()

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path not in ("/", "/page.html"):
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.end_headers()
                self.wfile.write((shell if self.path == "/" else fixture).encode("utf-8"))

            def do_POST(self):
                if self.path != "/result":
                    self.send_error(404)
                    return
                results.put(json.loads(self.rfile.read(min(1024, int(self.headers["Content-Length"])))))
                self.send_response(204)
                self.end_headers()

            def log_message(self, *args):
                pass

        with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                result = subprocess.run([
                    browser, "--headless=new", "--disable-gpu", "--disable-background-networking",
                    "--no-first-run", "--no-default-browser-check", f"--user-data-dir={root / 'profile'}",
                    "--virtual-time-budget=5000", "--dump-dom", f"http://127.0.0.1:{server.server_port}/",
                ], capture_output=True, timeout=35, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                try:
                    report = results.get(timeout=4)
                except Empty:
                    detail = result.stderr.decode("utf-8", "replace")[-450:]
                    raise RuntimeError(f"未收到测试结果，浏览器退出码 {result.returncode}。{detail}") from None
            finally:
                server.shutdown()
                thread.join()
        print(f"{width}×{height}", report)
        if report.get("error") or report.get("width") != width or not report.get("passed"):
            raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--browser", default=str(EDGE) if EDGE.is_file() else
                        (shutil.which("chromium") or shutil.which("google-chrome")))
    args = parser.parse_args()
    if not args.browser:
        parser.error("请用 --browser 提供 Edge 或 Chromium 的可执行文件路径")
    for size in ((1366, 768), (375, 812)):
        run(args.browser, *size)
