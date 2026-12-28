/* Several photographs as one paper: the server takes one file, so they are bound into one PDF here, one picture to a page. */
export class CannotOpen extends Error {
  constructor(n) {
    super(`This browser cannot open page ${n}. Send it as a separate paper.`);
    this.n = n;
  }
}
async function flat(file, n, side = 3000) {
  // upright as the camera meant it, no larger than is useful
  let b;
  try {
    b = await createImageBitmap(file, { imageOrientation: "from-image" });
  } catch {
    throw new CannotOpen(n);
  }
  const k = Math.min(1, side / Math.max(b.width, b.height)),
    w = Math.max(1, Math.round(b.width * k)),
    h = Math.max(1, Math.round(b.height * k)),
    c = document.createElement("canvas");
  c.width = w;
  c.height = h;
  const g = c.getContext("2d");
  g.fillStyle = "#fff";
  g.fillRect(0, 0, w, h);
  g.imageSmoothingQuality = "high";
  g.drawImage(b, 0, 0, w, h);
  b.close();
  const blob = await new Promise((ok) => c.toBlob(ok, "image/jpeg", 0.9));
  c.width = c.height = 0;
  if (!blob) throw new CannotOpen(n);
  return { w, h, jpeg: new Uint8Array(await blob.arrayBuffer()) };
}
export async function join(files, told) {
  const parts = [],
    at = [],
    enc = new TextEncoder();
  let n = 0;
  const put = (v) => {
      const b = typeof v === "string" ? enc.encode(v) : v;
      parts.push(b);
      n += b.length;
    },
    obj = (i, head, body) => {
      at[i] = n;
      put(`${i} 0 obj\n${head}\n`);
      if (body) {
        put("stream\n");
        put(body);
        put("\nendstream\n");
      }
      put("endobj\n");
    };
  put("%PDF-1.4\n");
  put(new Uint8Array([37, 226, 227, 207, 211, 10]));
  obj(1, "<</Type/Catalog/Pages 2 0 R>>");
  const kids = files.map((_, i) => 3 + i * 3);
  obj(2, `<</Type/Pages/Count ${files.length}/Kids[${kids.map((k) => k + " 0 R").join(" ")}]>>`);
  for (let i = 0; i < files.length; i++) {
    told?.(i + 1);
    const { w, h, jpeg } = await flat(files[i], i + 1),
      k = 72 / 200,
      W = (w * k).toFixed(2),
      H = (h * k).toFixed(2),
      o = kids[i],
      draw = enc.encode(`q ${W} 0 0 ${H} 0 0 cm /P Do Q`); // 200 dots to the inch: as the server draws it again
    obj(
      o,
      `<</Type/Page/Parent 2 0 R/MediaBox[0 0 ${W} ${H}]/Contents ${o + 1} 0 R/Resources<</XObject<</P ${o + 2} 0 R>>>>>>`,
    );
    obj(o + 1, `<</Length ${draw.length}>>`, draw);
    obj(
      o + 2,
      `<</Type/XObject/Subtype/Image/Width ${w}/Height ${h}/ColorSpace/DeviceRGB/BitsPerComponent 8/Filter/DCTDecode/Length ${jpeg.length}>>`,
      jpeg,
    );
  }
  const start = n,
    all = at.length;
  put(
    `xref\n0 ${all}\n0000000000 65535 f \n` +
      at
        .slice(1)
        .map((v) => String(v).padStart(10, "0") + " 00000 n \n")
        .join("") +
      `trailer\n<</Size ${all}/Root 1 0 R>>\nstartxref\n${start}\n%%EOF\n`,
  );
  return new Blob(parts, { type: "application/pdf" });
}
