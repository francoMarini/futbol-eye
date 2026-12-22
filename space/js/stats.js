// Turns the values of manifest.json and stats.json into what the page shows. Formatting only:
// every figure is computed by the pipeline.

// The colour each kit is drawn in, from RenderConfig.kit_colors_bgr. A unit test compares them.
const KIT_COLOR_NAMES = {
  '#a0a0a0': 'Black',
  '#f5f5f5': 'White',
  '#f03232': 'Red',
  '#ff8c00': 'Orange',
  '#ffe600': 'Yellow',
  '#00ff8c': 'Green',
  '#008cff': 'Blue',
  '#aa64ff': 'Purple',
};

/** "Blue team" and "Yellow team", or "Team 1" and "Team 2" unless both kits have their own name. */
export function teamNames(teamColors) {
  const [first, second] = teamColors.map((color) => KIT_COLOR_NAMES[color]);
  if (!first || !second || first === second) return ['Team 1', 'Team 2'];
  return [`${first} team`, `${second} team`];
}

/** Whole percentages of teams 0 and 1 that add up to 100, or null when nobody had the ball. */
export function possessionPercents(possession) {
  if (Object.keys(possession).length === 0) return null;
  const first = Math.round((possession[0] ?? 0) * 100); // a team without the ball has no key
  return [first, 100 - first];
}

/** "CC BY 3.0" from the SPDX identifier "CC-BY-3.0". */
export function licenseLabel(spdxId) {
  return spdxId.replaceAll('-', ' ');
}
