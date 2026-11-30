import { dayStartIso, nextDayStartIso } from "./format";

describe("day bounds", () => {
  it("cover exactly one local calendar day, including across a month end", () => {
    const start = new Date(dayStartIso("2026-01-31"));
    const next = new Date(nextDayStartIso("2026-01-31"));
    expect([start.getFullYear(), start.getMonth(), start.getDate(), start.getHours()]).toEqual([2026, 0, 31, 0]);
    expect([next.getFullYear(), next.getMonth(), next.getDate(), next.getHours()]).toEqual([2026, 1, 1, 0]);
  });
});