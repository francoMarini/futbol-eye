import { licenseLabel, possessionPercents, teamNames } from './stats.js';

const byId = (id) => document.getElementById(id);
const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)');

let clips = [];
let lastRequest = 0;

/** A new element. Strings among the children become text, never markup. */
function element(tag, properties = {}, ...children) {
  const node = Object.assign(document.createElement(tag), properties);
  node.append(...children);
  return node;
}

/** A link that opens a new tab, or only its text when `url` is not https. */
function link(url, text, title = '') {
  if (!URL.canParse(url) || new URL(url).protocol !== 'https:') return text;
  return element('a', { href: url, title, target: '_blank', rel: 'noopener' }, text);
}

function creditLinks(clip) {
  return [
    link(clip.source_url, clip.attribution, clip.title),
    ', ',
    link(clip.license_url, licenseLabel(clip.license)),
  ];
}

/** A block in the colour of a team, `percent` wide when given. */
function swatch(color, percent) {
  const node = element('i');
  node.style.background = color;
  if (percent !== undefined) node.style.width = `${percent}%`;
  return node;
}

async function fetchJson(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${url}: HTTP ${response.status}`);
  return response.json();
}

function renderPicker() {
  byId('clips').replaceChildren(
    ...clips.map((clip) => {
      const button = element(
        'button',
        { type: 'button', ariaPressed: 'false' },
        element('img', { src: clip.poster, alt: '' }),
        element('b', {}, clip.match),
      );
      button.addEventListener('click', () => show(clip, true));
      return element('div', {}, button, element('small', {}, 'Video: ', ...creditLinks(clip)));
    }),
  );
}

function shareColumn(percent, name) {
  const number = element('div', { className: 'number' }, `${percent}`, element('small', {}, '%'));
  return element('div', {}, number, name);
}

function teamTable(stats, team, name) {
  const color = stats.team_colors[team];
  const rows = stats.tracks
    .filter((track) => track.team === team)
    .map((track) =>
      element(
        'tr',
        {},
        element('td', {}, `#${track.track_id}`),
        element('td', {}, swatch(color, (track.visible_s / stats.clip.duration_s) * 100)),
        element('td', {}, `${track.visible_s.toFixed(1)} s`),
      ),
    );
  return element(
    'table',
    {},
    element('caption', {}, swatch(color), name),
    element(
      'thead',
      {},
      element('tr', {}, element('th', {}, 'Track'), element('th', { colSpan: 2 }, 'Visible')),
    ),
    element('tbody', {}, ...rows),
  );
}

/** Everything the page shows from `stats`, built without touching the page. */
function buildFigures(stats) {
  const names = teamNames(stats.team_colors);
  const percents = possessionPercents(stats.possession);
  return {
    seconds: Math.round(stats.clip.duration_s),
    hasShares: percents !== null,
    shares: (percents ?? []).map((percent, team) => shareColumn(percent, names[team])),
    bar: (percents ?? []).map((percent, team) => swatch(stats.team_colors[team], percent)),
    tables: names.map((name, team) => teamTable(stats, team, name)),
  };
}

/** The figures of `clip`, or null when its stats cannot be loaded or used. */
async function loadFigures(clip) {
  try {
    return buildFigures(await fetchJson(clip.stats));
  } catch (error) {
    console.error(`${clip.stats}:`, error);
    return null;
  }
}

function renderFigures(figures) {
  byId('no-possession').hidden = figures.hasShares;
  byId('shares').hidden = !figures.hasShares;
  byId('share').replaceChildren(...figures.shares);
  byId('bar').replaceChildren(...figures.bar);
  byId('teams').replaceChildren(...figures.tables);
  for (const node of document.querySelectorAll('[data-duration]')) {
    node.textContent = figures.seconds;
  }
}

function renderClip(clip, figures, play) {
  byId('clips')
    .querySelectorAll('button')
    .forEach((button, index) => {
      button.ariaPressed = String(clips[index] === clip);
    });

  const video = byId('video');
  video.ariaLabel = `${clip.match}, annotated video`;
  video.poster = clip.poster;
  video.src = clip.video;
  // The browser may refuse to play; the controls are there for that.
  if (play && !reducedMotion.matches) video.play().catch(() => {});

  byId('match').textContent = clip.match;
  const cut = figures ? `Cut to ${figures.seconds} s` : 'Cut';
  byId('credit').replaceChildren(
    'Video by ',
    ...creditLinks(clip),
    `. ${cut}, sound removed, analysis drawn on top. `,
    `Processed in ${Math.round(clip.processing_seconds)} s on CPU.`,
  );

  byId('stats-error').hidden = figures !== null;
  byId('possession').hidden = figures === null;
  byId('tracks').hidden = figures === null;
  if (figures) renderFigures(figures);
}

/** Load the figures of `clip`, then change everything at once: video and figures always match. */
async function show(clip, play) {
  lastRequest += 1;
  const request = lastRequest;
  const figures = await loadFigures(clip);
  if (request === lastRequest) renderClip(clip, figures, play); // else another clip was chosen
}

async function start() {
  try {
    ({ clips } = await fetchJson('manifest.json'));
    renderPicker();
    await show(clips[0], false);
    byId('demo').hidden = false;
  } catch (error) {
    console.error(error);
    byId('manifest-error').hidden = false;
  }
}

start();
