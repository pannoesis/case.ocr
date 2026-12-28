/* What nobody read on a page (rules, stamps, faces, signatures) as a faint picture in one colour, for the clean copy.
   In: {bitmap, wipe: [[x0,y0,x1,y1]...], color: [r,g,b]} with places as parts of the picture. Out: a PNG. */
onmessage = async ({ data: { bitmap, wipe, tables = [], color } }) => {
  try {
    const k = Math.min(1, 1300 / Math.max(bitmap.width, bitmap.height)),
      w = Math.round(bitmap.width * k),
      h = Math.round(bitmap.height * k),
      c = new OffscreenCanvas(w, h),
      x = c.getContext("2d", { willReadFrequently: true });
    x.drawImage(bitmap, 0, 0, w, h);
    bitmap.close();
    const im = x.getImageData(0, 0, w, h),
      d = im.data,
      g = new Float32Array(w * h),
      I = new Float64Array((w + 1) * (h + 1));
    for (let i = 0; i < g.length; i++) g[i] = (d[i * 4] * 77 + d[i * 4 + 1] * 150 + d[i * 4 + 2] * 29) / 256;
    for (let y = 0; y < h; y++) {
      let s = 0;
      for (let q = 0; q < w; q++) {
        s += g[y * w + q];
        I[(y + 1) * (w + 1) + q + 1] = I[y * (w + 1) + q + 1] + s;
      }
    }
    const mean = (q, y, r) => {
      const a = Math.max(0, q - r),
        b = Math.min(w, q + r + 1),
        e = Math.max(0, y - r),
        f = Math.min(h, y + r + 1);
      return (I[f * (w + 1) + b] - I[e * (w + 1) + b] - I[f * (w + 1) + a] + I[e * (w + 1) + a]) / ((b - a) * (f - e));
    };
    const R = Math.round(w / 40),
      ink = new Float32Array(w * h),
      on = new Uint8Array(w * h);
    let m = 0,
      n = 0;
    for (let y = 0; y < h; y++) for (let q = 0; q < w; q++) ink[y * w + q] = mean(q, y, R) - mean(q, y, 1);
    for (let i = 0; i < ink.length; i += 7)
      if (ink[i] < 0) {
        m -= ink[i];
        n++;
      }
    const grain = m / Math.max(1, n),
      firm = Math.max(15, 3.5 * grain),
      faint = Math.max(8, 2.2 * grain);
    for (let i = 0; i < on.length; i++) on[i] = ink[i] > faint ? 1 : 0; // the grain is measured where no ink is
    for (const [a, b, e, f] of wipe)
      for (let y = Math.max(0, Math.floor(b * h)); y < Math.min(h, f * h); y++)
        on.fill(0, y * w + Math.max(0, Math.floor(a * w)), y * w + Math.min(w, Math.ceil(e * w)));
    for (const [a, b, e, f] of tables) {
      // the clean copy draws its own table: long straight strokes go
      const x0 = Math.max(0, Math.floor(a * w) - 6),
        x1 = Math.min(w, Math.ceil(e * w) + 6),
        y0 = Math.max(0, Math.floor(b * h) - 6),
        y1 = Math.min(h, Math.ceil(f * h) + 6),
        gone = new Uint8Array(w * h),
        far = Math.round(w / 45),
        lane = (q, step, n) => {
          let s = 0;
          for (let i = 0; i <= n; i++)
            if (i < n && on[q + i * step]) s++;
            else {
              if (s > far) for (let j = i - s; j < i; j++) gone[q + j * step] = 1;
              s = 0;
            }
        };
      for (let y = y0; y < y1; y++) lane(y * w + x0, 1, x1 - x0);
      for (let q = x0; q < x1; q++) lane(y0 * w + q, w, y1 - y0);
      for (let y = y0 + 1; y < y1 - 1; y++)
        for (let q = x0 + 1; q < x1 - 1; q++) {
          const i = y * w + q;
          if (gone[i]) for (const j of [i, i - 1, i + 1, i - w, i + w]) on[j] = 0;
        }
    }
    const seen = new Uint8Array(w * h),
      st = new Int32Array(w * h),
      least = Math.max(14, w / 45),
      raw = on.slice();
    for (let i = 0; i < on.length; i++)
      if (on[i] && !seen[i]) {
        // specks go, and the dark table round the sheet
        let a = 0,
          e = 1,
          rim = false,
          sure = 0;
        st[0] = i;
        seen[i] = 1;
        while (a < e) {
          const q = st[a++],
            qx = q % w;
          if (ink[q] > firm) sure++;
          if (qx < 3 || qx > w - 4 || q < 3 * w || q > on.length - 3 * w) rim = true;
          for (const j of [q - 1, q + 1, q - w, q + w, q - w - 1, q - w + 1, q + w - 1, q + w + 1])
            if (j >= 0 && j < on.length && on[j] && !seen[j] && Math.abs((j % w) - qx) < 2) {
              seen[j] = 1;
              st[e++] = j;
            }
        }
        if (rim) for (let j = 0; j < e; j++) raw[st[j]] = 0;
        if (e < least || rim || sure < Math.max(3, e * 0.06)) for (let j = 0; j < e; j++) on[st[j]] = 0;
      }
    /* what stays is drawn as softly as it lies on the paper, with the thin ink round it: a face or a round stamp cut hard into ink and no ink falls to pieces */
    const z = Math.max(4, Math.round(w / 90)),
      nx = Math.ceil(w / z),
      ny = Math.ceil(h / z),
      many = new Uint16Array(nx * ny),
      near = new Uint8Array(nx * ny),
      gone = new Uint8Array(w * h);
    for (let i = 0; i < on.length; i++) if (raw[i]) many[((i / w / z) | 0) * nx + (((i % w) / z) | 0)]++;
    for (let y = 0; y < ny; y++)
      for (let q = 0; q < nx; q++) {
        let s = 0;
        for (let b = -1; b < 2; b++)
          for (let a = -1; a < 2; a++)
            if (y + b >= 0 && y + b < ny && q + a >= 0 && q + a < nx) s += many[(y + b) * nx + q + a];
        near[y * nx + q] = s > 4.5 * z ? 1 : 0;
      }
    for (const [a, b, e, f] of [...wipe, ...tables])
      for (let y = Math.max(0, Math.floor(b * h)); y < Math.min(h, f * h); y++)
        gone.fill(1, y * w + Math.max(0, Math.floor(a * w)), y * w + Math.min(w, Math.ceil(e * w)));
    for (let i = 0; i < on.length; i++) {
      const y = (i / w) | 0,
        q = i % w,
        soft = !gone[i] && near[((y / z) | 0) * nx + ((q / z) | 0)] ? (ink[i] - grain) * 3.2 : 0;
      d[i * 4] = color[0];
      d[i * 4 + 1] = color[1];
      d[i * 4 + 2] = color[2];
      d[i * 4 + 3] = Math.max(0, Math.min(255, on[i] ? 60 + ink[i] * 2.6 : soft));
    }
    x.putImageData(im, 0, 0);
    postMessage({ blob: await c.convertToBlob({ type: "image/png" }) });
  } catch (e) {
    postMessage({ error: String(e) });
  }
};
