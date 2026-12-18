export const pad2 = (n: number): string => String(n).padStart(2, "0");

/* Calendar times here are "floating": the clock reading on the wall, with no zone. So the end is the start plus 15 minutes of wall-clock,
   worked out on plain numbers. Adding real minutes to a Date goes wrong across a clock change, where an hour repeats or is skipped. */
const wall = (d: Date, plusMinutes: number): Date => new Date(Date.UTC(d.getFullYear(), d.getMonth(), d.getDate(), d.getHours(), d.getMinutes() + plusMinutes));
const stamp = (d: Date): string => `${d.getUTCFullYear()}${pad2(d.getUTCMonth() + 1)}${pad2(d.getUTCDate())}T${pad2(d.getUTCHours())}${pad2(d.getUTCMinutes())}00`;

/* The hour that is skipped when the clocks go forward does not exist, and a Date quietly moves it an hour later. */
export function timeExists(y: number, month: number, d: number, hh: number, mm: number): boolean {
  const t = new Date(y, month - 1, d, hh, mm);
  return t.getFullYear() === y && t.getMonth() === month - 1 && t.getDate() === d && t.getHours() === hh && t.getMinutes() === mm;
}

/** The furthest day a reminder can be set for: a year from `from`. Practice a year away needs no reminder, and a calendar file only holds four-digit years. */
export const lastDay = (from: Date): Date => new Date(from.getFullYear() + 1, from.getMonth(), from.getDate());

/** The event's start and end as wall-clock times. Throws a RangeError for a time a calendar file cannot hold. */
export function eventTimes(start: Date): { start: string; end: string } {
  if (Number.isNaN(start.getTime())) throw new RangeError("Not a time");
  let end = wall(start, 15);
  // An end inside the hour skipped by a spring clock change does not exist on the wall. Fifteen real minutes after the start does.
  if (!Number.isNaN(end.getTime()) && !timeExists(end.getUTCFullYear(), end.getUTCMonth() + 1, end.getUTCDate(), end.getUTCHours(), end.getUTCMinutes())) {
    const real = new Date(start.getTime() + 15 * 60_000);
    end = new Date(Date.UTC(real.getFullYear(), real.getMonth(), real.getDate(), real.getHours(), real.getMinutes()));
  }
  const first = wall(start, 0);
  if ([first, end].some((d) => Number.isNaN(d.getTime()) || d.getUTCFullYear() < 1 || d.getUTCFullYear() > 9999)) throw new RangeError("Too far ahead for a calendar");
  return { start: stamp(first), end: stamp(end) };
}

/* One 15-minute calendar event, made in the browser. Nothing is sent anywhere. */
export function reminderFile(start: Date, url: string, made = new Date(), uid?: string): string {
  const times = eventTimes(start);
  // Named by when it starts, so downloading the same reminder twice gives a calendar the same event, not a second one.
  const id = uid ?? `warmup-${times.start}`;
  const created = made.toISOString().replace(/[-:]/g, "").replace(/\.\d+/, "");
  return (
    [
      "BEGIN:VCALENDAR",
      "VERSION:2.0",
      "PRODID:-//Knucklephabet//Reminder//EN",
      "BEGIN:VEVENT",
      `UID:${id}@knucklephabet`,
      `DTSTAMP:${created}`,
      `DTSTART:${times.start}`,
      `DTEND:${times.end}`,
      "SUMMARY:Fingerspelling warm-up (2 minutes)",
      `DESCRIPTION:Open Knucklephabet and do your warm-up.\\n${url}`,
      `URL:${url}`,
      "END:VEVENT",
      "END:VCALENDAR",
    ].join("\r\n") + "\r\n"
  );
}
