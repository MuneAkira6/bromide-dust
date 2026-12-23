"""compare.html: flip between the scan and the cleaned version with the space bar."""
import json

PAGE = """<!doctype html><meta charset="utf-8"><title>bromide-dust</title>
<style>
body{margin:0;background:#1e1e1e;color:#ddd;font:14px system-ui,sans-serif}
#bar{position:fixed;inset:0 0 auto;padding:8px 14px;background:#111c;z-index:2}
#tag{display:inline-block;min-width:70px;padding:2px 8px;border-radius:4px;margin:0 10px;text-align:center}
#wrap{position:absolute;inset:40px 0 0;overflow:auto;text-align:center}
img{display:block;margin:0 auto}.fit img{max-height:calc(100vh - 44px);max-width:100vw}
</style>
<div id="bar"><b id="name"></b><span id="tag"></span>Space: scan / cleaned &nbsp; ← →: other scans &nbsp;
F: fit / 100 % &nbsp; B: brighten the shadows &nbsp; R: what changed (red), left alone (yellow)</div>
<div id="wrap" class="fit"><img id="im"></div>
<script>
const N = __ITEMS__, T = {o: ["scan", "#844"], c: ["cleaned", "#284"], r: ["changes", "#446"]};
let i = 0, mode = "o", fit = true, bright = false;
const $ = id => document.getElementById(id);
function show() {
  $("im").src = N[i][mode];
  $("im").style.filter = bright && mode != "r" ? "brightness(2.6)" : "none";
  $("name").textContent = `${N[i].n} (${i + 1}/${N.length})`;
  [$("tag").textContent, $("tag").style.background] = T[mode];
  $("wrap").className = fit ? "fit" : "";
}
document.addEventListener("keydown", e => {
  const k = e.key.toLowerCase();
  if (k == " ") { mode = mode == "o" ? "c" : "o"; e.preventDefault(); }
  else if (k == "arrowright") i = (i + 1) % N.length;
  else if (k == "arrowleft") i = (i - 1 + N.length) % N.length;
  else if (k == "f") fit = !fit;
  else if (k == "b") bright = !bright;
  else if (k == "r") mode = mode == "r" ? "o" : "r";
  else return;
  show();
});
show();
</script>
"""


def page(items):
    """items: [(name, URL of the scan), ...]"""
    data = [dict(n=n, o=url, c=f"{n}_clean.png", r=f"{n}_review.jpg") for n, url in items]
    return PAGE.replace("__ITEMS__", json.dumps(data, ensure_ascii=False).replace("<", "\\u003c"))
