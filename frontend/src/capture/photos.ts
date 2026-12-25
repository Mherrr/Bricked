/** Getting photos ready to send: small enough to upload quickly, with the lens details kept. */

export const LONG_SIDE = 1280;

/**
 * The metadata block of a JPEG, exactly as the camera wrote it. Shrinking a
 * photo in the browser throws this away, and the server wants the lens and the
 * phone's tilt out of it. The server keeps those two facts and nothing else.
 */
export function exifOf(bytes: Uint8Array): Uint8Array<ArrayBuffer> | null {
  if (bytes[0] !== 0xff || bytes[1] !== 0xd8) return null;
  let i = 2;
  while (i + 4 <= bytes.length && bytes[i] === 0xff) {
    const marker = bytes[i + 1];
    if (marker === 0xff) { i++; continue; }             // padding
    if (marker === 0xda || marker === 0xd9) return null; // picture data starts: no metadata
    const size = (bytes[i + 2] << 8) | bytes[i + 3];
    const start = i + 4;
    const isExif = marker === 0xe1 && String.fromCharCode(...bytes.subarray(start, start + 4)) === "Exif";
    if (isExif && start + size - 2 <= bytes.length) return new Uint8Array(bytes.subarray(start, start + size - 2));
    i += 2 + size;
  }
  return null;
}

/** iPhone originals. They are small and keep their metadata, and the server reads them, so they go as they are. */
export function isHeic(bytes: Uint8Array): boolean {
  const text = String.fromCharCode(...bytes.subarray(4, 12));
  return /^ftyp(hei|hev|mif1|msf1)/.test(text);
}

/** File names sort the way people count: photo 2 before photo 10. */
export const inOrder = (files: File[]) =>
  [...files].sort((a, b) => a.name.localeCompare(b.name, undefined, { numeric: true, sensitivity: "base" }));

export async function toJpeg(source: CanvasImageSource, width: number, height: number, longSide = LONG_SIDE): Promise<Blob> {
  const scale = Math.min(1, longSide / Math.max(width, height));
  const canvas = document.createElement("canvas");
  canvas.width = Math.round(width * scale);
  canvas.height = Math.round(height * scale);
  const context = canvas.getContext("2d")!;
  context.imageSmoothingQuality = "high";
  context.drawImage(source, 0, 0, canvas.width, canvas.height);
  return new Promise((done, fail) => canvas.toBlob((b) => (b ? done(b) : fail(new Error("This photo couldn't be read."))), "image/jpeg", 0.92));
}

/** A photo from the library, shrunk here if this browser can open it and sent as it is if not. */
export async function prepare(file: File): Promise<{ photo: Blob; exif: Blob | null }> {
  const head = new Uint8Array(await file.slice(0, 262_144).arrayBuffer());
  if (isHeic(head)) return { photo: file, exif: null };
  const url = URL.createObjectURL(file);
  try {
    const image = new Image();
    image.src = url;
    await image.decode();
    const exif = exifOf(head);
    return { photo: await toJpeg(image, image.naturalWidth, image.naturalHeight), exif: exif && new Blob([exif]) };
  } catch {
    return { photo: file, exif: null };                 // this browser can't open it; perhaps the server can
  } finally {
    URL.revokeObjectURL(url);
  }
}

/** Do `work` on every item, a few at a time. */
export async function pool<T>(items: T[], at_once: number, work: (item: T, index: number) => Promise<void>) {
  let next = 0;
  await Promise.all(Array.from({ length: Math.min(at_once, items.length) }, async () => {
    while (next < items.length) {
      const i = next++;
      await work(items[i], i);
    }
  }));
}
