import { describe, expect, it } from "vitest";
import { aimOf, turnBetween } from "./motion";
import { exifOf, inOrder, isHeic } from "./photos";
import { heightAdvice, LAPS, lapOf } from "./plan";

const deg = 180 / Math.PI;

describe("aimOf", () => {
  it("is level when the phone is held upright", () => {
    const { tilt, roll } = aimOf(0, 90, 0);
    expect(tilt * deg).toBeCloseTo(0);
    expect(roll * deg).toBeCloseTo(0);
  });
  it("points straight down when the phone lies on its back", () => {
    expect(aimOf(123, 0, 0).tilt * deg).toBeCloseTo(90);
  });
  it("reads tilt when leaning the phone forward", () => {
    expect(aimOf(40, 60, 0).tilt * deg).toBeCloseTo(30);
    expect(aimOf(40, 110, 0).tilt * deg).toBeCloseTo(-20);
  });
  it("goes up by the same amount as the person walks round anticlockwise", () => {
    // Walking anticlockwise round an object while facing it turns the phone anticlockwise too.
    const at = [0, 45, 90, 180, 300].map((a) => aimOf(a, 80, 0).heading);
    expect(at.map((h) => Math.round(((turnBetween(at[0], h) * deg) + 360) % 360))).toEqual([0, 45, 90, 180, 300]);
  });
  it("ignores quarter turns of the picture", () => {
    expect(Math.abs(aimOf(0, 0, 90).roll * deg)).toBeLessThan(1e-6);
    expect(Math.abs(aimOf(0, 0, -90).tilt * deg)).toBeLessThan(1e-6);
  });
});

describe("exifOf", () => {
  const segment = (marker: number, body: number[]) => [0xff, marker, (body.length + 2) >> 8, (body.length + 2) & 255, ...body];
  const exif = [..."Exif\0\0"].map((c) => c.charCodeAt(0)).concat([1, 2, 3]);
  it("finds the block behind other segments", () => {
    const file = new Uint8Array([0xff, 0xd8, ...segment(0xe0, [9, 9]), ...segment(0xe1, exif), ...segment(0xda, [0])]);
    expect([...exifOf(file)!]).toEqual(exif);
  });
  it("returns nothing for photos without one, cut-off files and other formats", () => {
    expect(exifOf(new Uint8Array([0xff, 0xd8, ...segment(0xda, [0]), ...segment(0xe1, exif)]))).toBeNull();
    expect(exifOf(new Uint8Array([0xff, 0xd8, 0xff, 0xe1, 0xff, 0xff, ...exif]))).toBeNull();
    expect(exifOf(new Uint8Array([0x89, 0x50, 0x4e, 0x47]))).toBeNull();
    expect(exifOf(new Uint8Array())).toBeNull();
  });
});

it("recognises iPhone originals", () => {
  const file = (kind: string) => new Uint8Array([0, 0, 0, 24, ...[...`ftyp${kind}`].map((c) => c.charCodeAt(0)), 0, 0]);
  expect(["heic", "heix", "mif1", "avif", "isom"].map((k) => isHeic(file(k)))).toEqual([true, true, true, false, false]);
  expect(isHeic(new Uint8Array([0xff, 0xd8]))).toBe(false);
});

it("sorts photos the way people number them", () => {
  const names = ["IMG_10.jpg", "IMG_2.jpg", "img_1.jpg"].map((n) => new File([], n));
  expect(inOrder(names).map((f) => f.name)).toEqual(["img_1.jpg", "IMG_2.jpg", "IMG_10.jpg"]);
});

it("knows the laps and when the phone is at the wrong height", () => {
  expect([0, 7, 8, 15].map(lapOf)).toEqual([0, 0, 1, 1]);
  expect(heightAdvice(LAPS[0].tilt, LAPS[0])).toBeNull();
  expect(heightAdvice(0.1, LAPS[1])).toBe("Raise the phone");
  expect(heightAdvice(1.2, LAPS[1])).toBe("Lower the phone");
});
