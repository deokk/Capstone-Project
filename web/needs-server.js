/**
 * 이 페이지들은 로컬 HTTP 서버에서 열어야 한다는 안내.
 *
 * ES 모듈과 fetch는 file:// 에서 교차 출처로 막힌다. 그런데 실패하는 지점이
 * 모듈 import라서 페이지 안의 try/catch에 걸리지 않고, 화면은 "불러오는 중"에서
 * 그대로 멈춘다. 사용자 입장에서는 이유 없이 작동하지 않는 것으로 보인다.
 *
 * 그래서 모듈을 기다리지 않는 평범한 스크립트로 먼저 실어 두고, 출처가 HTTP가
 * 아니면 즉시 설명을 띄운다. 조건을 file:// 하나로 좁히지 않는 이유는, 같은
 * 제약이 data: 스냅샷이나 다른 비-HTTP 출처에서도 똑같이 걸리기 때문이다.
 * 서버에서 연 경우에는 아무 일도 하지 않는다.
 */
(function () {
  if (location.protocol === "http:" || location.protocol === "https:") return;

  var PORT = 8731;

  function pageName() {
    var name = (location.pathname || "").split("/").pop();
    return name && name.indexOf(".html") > 0 ? name : "simulator.html";
  }

  var box = document.createElement("div");
  box.setAttribute("role", "alert");
  box.style.cssText =
    "margin:1rem 0;padding:1rem 1.2rem;border:1px solid #b45309;border-radius:8px;" +
    "background:#fffbeb;color:#442b00;font-size:0.92rem;line-height:1.65;";
  box.innerHTML =
    "<strong>로컬 서버에서 열어야 합니다.</strong><br />" +
    "이 페이지는 학습된 모델을 <code>fetch</code>로 읽고 ES 모듈을 쓰는데, " +
    "파일을 직접 열면(<code>file://</code>) 브라우저가 둘 다 막습니다. " +
    "현재 출처는 <code>" + location.protocol + "</code> 입니다. " +
    "프로젝트 폴더에서 아래를 실행한 뒤 " +
    "<code>http://127.0.0.1:" + PORT + "/web/" + pageName() + "</code> 로 접속하세요." +
    "<pre style=\"margin:0.6rem 0 0;padding:0.6rem 0.8rem;background:#fff;" +
    "border:1px solid #f0d9a8;border-radius:6px;overflow:auto;\">" +
    "python3 -m http.server " + PORT + " --bind 127.0.0.1</pre>";

  function show() {
    var status = document.getElementById("status");
    if (status) status.textContent = "로컬 서버가 필요합니다 — 아래 안내를 보세요.";
    document.body.insertBefore(box, document.body.firstChild);
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", show);
  } else {
    show();
  }
})();
