// 同一页只读本地的 trace.js，不依赖网络、模型运行时或外部脚本。
const get = id => document.getElementById(id);
const fixed = (n, places = 3) => n.toFixed(places).replace("-", "−");
const percent = (n, places = 2) => fixed(n * 100, places) + "%";
const signed = n => (n >= 0 ? "+" : "") + fixed(n);

function choose(id, labels, selected, pick) {
  const group = get(id);
  // 换局面时保留按钮和键盘焦点。
  while (group.childElementCount < labels.length) {
    group.append(document.createElement("button"));
  }
  labels.forEach((label, i) => {
    const button = group.children[i];
    button.textContent = label;
    button.setAttribute("aria-pressed", i === selected);
    button.onclick = () => pick(i);
  });
}

function paint(canvas, [width, height, hex], gray = false) {
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d");
  const image = ctx.createImageData(width, height);
  const colors = gray ? [[254,254,254],[110,118,128],[14,31,50]]
                      : [[240,246,252],[69,143,210],[18,63,126]];
  for (let i = 0; i < width * height; i++) {
    const v = parseInt(hex.slice(i*2, i*2+2), 16) / 255 * 2;
    const a = v < 1 ? 0 : 1;
    for (let j = 0; j < 3; j++) {
      image.data[4*i+j] = colors[a][j] + (v-a) * (colors[a+1][j] - colors[a][j]);
    }
    image.data[4*i+3] = 255;
  }
  ctx.putImageData(image, 0, 0);
}

function showLayers(maps, names, captions) {
  const root = get("layers");
  root.querySelectorAll("figure.generated").forEach(node => node.remove());
  maps.forEach((map, i) => {
    const figure = document.createElement("figure");
    figure.className = "generated";
    figure.innerHTML = '<h3></h3><div class="map"><canvas></canvas></div><figcaption></figcaption>';
    figure.querySelector("h3").textContent = names[i];
    figure.querySelector("figcaption").innerHTML = captions[i] || "";
    paint(figure.querySelector("canvas"), map);
    root.append(figure);
  });
}
