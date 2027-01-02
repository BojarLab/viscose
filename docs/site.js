// The docs' page script: the palette and theme of the page and its figures, search, and code that runs where it stands
const root = document.documentElement, up = root.dataset.up
const $ = (s, at = document) => at.querySelector(s), $$ = (s, at = document) => [...at.querySelectorAll(s)]
const keep = (k, v) => { try { localStorage.setItem(k, v) } catch (e) {} }
const el = (tag, props = {}, ...kids) => { const e = Object.assign(document.createElement(tag), props); e.append(...kids); return e }

// Figures: each is fetched once it comes near the window, in the page's palette
const files = new Map()
const fetched = (url) => files.get(url) || files.set(url, fetch(url).then((r) => { if (!r.ok) throw new Error(url); return r.text() })).get(url)

function show(figure, svg) {
  figure.innerHTML = svg.slice(svg.indexOf('<svg'))
  const [, , w, h] = $('svg', figure).getAttribute('viewBox').split(' ')
  figure.style.setProperty('--w', w)
  figure.style.setProperty('--h', h)
  figure.parentNode.classList.contains('wipe') && ['--w', '--h'].forEach((k, i) => figure.parentNode.style.setProperty(k, [w, h][i]))
  // Markup set this way never runs its scripts, which make the figure answer the pointer
  $$('script', figure).forEach((old) => {
    const s = document.createElementNS('http://www.w3.org/2000/svg', 'script')
    s.textContent = old.textContent
    old.replaceWith(s)
  })
}

// A phone gets the version that is laid out for it, where a figure has one
const phone = matchMedia('(max-width: 600px)')
const small = (figure) => phone.matches && JSON.parse(figure.dataset.sizes || '{"lumen": []}').lumen.length > 2
const file = (figure, palette) => `${figure.dataset.figure}-${palette}${small(figure) ? '-small' : ''}.svg`
phone.addEventListener('change', () => draw(root.dataset.palette, (turn) => turn()))

const near = new IntersectionObserver((seen) => seen.forEach(({isIntersecting, target}) => {
  if (!isIntersecting) return
  near.unobserve(target)
  target.dataset.near = ''
  const palette = root.dataset.palette
  fetched(file(target, palette)).then((svg) => { if (root.dataset.palette === palette && !target.dataset.own) show(target, svg) })
}), {rootMargin: '700px'})

// The room that a figure takes, before it is there; one in the playground says so once it is
function place(figure) {
  if (!figure.dataset.sizes) return
  const [w, h] = JSON.parse(figure.dataset.sizes)[root.dataset.palette].slice(small(figure) ? 2 : 0)
  figure.style.setProperty('--w', w)
  figure.style.setProperty('--h', h)
}

// What follows the palette and the theme apart from the figures: pictures, the palette's name in code, and the buttons
function dress() {
  const palette = root.dataset.palette, dark = root.classList.contains('dark') ? '-dark' : ''
  $$('[data-thumb]').forEach((i) => { i.src = `${i.dataset.thumb}-${palette}${dark}.webp` })
  $$('[data-played]').forEach((i) => { i.src = `${i.dataset.played}-${palette}${dark}${i.dataset.suffix}` })
  $$('.word').forEach((w) => { w.textContent = palette })
  $$('[data-set]').forEach((b) => b.setAttribute('aria-checked', b.dataset.set === palette))
}

// A new look fades in, unless the reader wants no motion. The next one cuts a fade short, which is no error
function fade(turn) {
  if (!document.startViewTransition || matchMedia('(prefers-reduced-motion: reduce)').matches) return turn()
  document.startViewTransition(turn).ready.catch(() => {})
}

// Every figure that is there in a palette, of which the last one asked for stays
let wanted
async function draw(palette, change) {
  wanted = palette
  const figures = $$('figure[data-near]').filter((f) => !f.dataset.own)
  const drawings = await Promise.all(figures.map((f) => fetched(file(f, palette))))
  if (wanted !== palette) return
  change(() => {
    root.dataset.palette = palette
    $$('figure[data-figure]').filter((f) => !f.dataset.own).forEach(place)
    figures.forEach((f, i) => show(f, drawings[i]))
    dress()
  })
}

function choose(palette) {
  keep('palette', palette)
  draw(palette, fade)
  document.dispatchEvent(new CustomEvent('palette', {detail: palette}))
}

// Code: copied in the page's palette
const own = (code) => code.replaceAll("palette = 'lumen'", `palette = '${root.dataset.palette}'`)

// Python in the browser, started by the first run
let worker, turn = 0
const waiting = new Map()
function ask(message, state) {
  if (!worker) {
    worker = new Worker(new URL(up + 'worker.js', location.href), {type: 'module'})
    worker.onmessage = ({data}) => {
      const w = waiting.get(data.id)
      if (data.state) return w && w.state(data.state)
      waiting.delete(data.id)
      data.error ? w.reject(new Error(data.error)) : w.resolve(data.result)
    }
    worker.onerror = (e) => { waiting.forEach((w) => w.reject(new Error(e.message || 'Python did not start'))); waiting.clear(); worker = null }
  }
  return new Promise((resolve, reject) => {
    waiting.set(++turn, {resolve, reject, state})
    worker.postMessage({...message, id: turn, base: new URL(up || './', location.href).href})
  })
}

// Python's words in the page's colors while it is edited
const WORDS = /("""[\s\S]*?"""|'''[\s\S]*?'''|'(?:\\.|[^'\\\n])*'|"(?:\\.|[^"\\\n])*")|(#[^\n]*)|\b(import|from|as|def|return|for|in|if|else|elif|while|with|lambda|not|and|or|is|None|True|False|class|try|except|raise|yield)\b|\b(\d[\d_.]*(?:e-?\d+)?)\b/g
const escaped = (s) => s.replace(/[&<>]/g, (c) => ({'&': '&amp;', '<': '&lt;', '>': '&gt;'})[c])
function painted(code) {
  let out = '', at = 0
  for (const m of code.matchAll(WORDS)) {
    out += escaped(code.slice(at, m.index)) + `<span class="${m[1] ? 's1' : m[2] ? 'c1' : m[3] ? 'k' : 'mi'}">${escaped(m[0])}</span>`
    at = m.index + m[0].length
  }
  return out + escaped(code.slice(at))
}

function editor(box, figure, start) {
  const area = el('textarea', {value: start, spellcheck: false, autocapitalize: 'off', ariaLabel: 'Python code'})
  const shown = el('code'), state = el('span', {className: 'state'}), trouble = el('p', {className: 'trouble', hidden: true})
  state.setAttribute('role', 'status')
  const paint = () => { shown.innerHTML = painted(area.value) + '\n' }
  const go = el('button', {className: 'act', textContent: 'Run'})
  const saves = ['pdf', 'svg', 'png', 'pptx'].map((kind) => el('button', {className: 'act quiet', textContent: {pdf: 'PDF', svg: 'SVG', png: 'PNG', pptx: 'PowerPoint'}[kind], hidden: true, onclick: () => save(kind)}))
  let drawn = false, busy = false
  const say = (text) => { state.textContent = text }
  async function work(message, done) {
    if (busy) return
    busy = go.disabled = true
    trouble.hidden = true
    try { done(await ask(message, say)); say('') } catch (e) { say(''); trouble.textContent = e.message; trouble.hidden = false }
    busy = go.disabled = false
  }
  const run = () => work({code: area.value, key: box.dataset.key}, ({svg, out}) => {
    if (svg) { figure.dataset.own = ''; figure.dataset.near = ''; show(figure, svg); drawn = true; saves.forEach((b) => { b.hidden = false }) }
    if (out) { trouble.textContent = out; trouble.hidden = false }
  })
  const save = (kind) => work({save: kind, key: box.dataset.key}, ({bytes}) => {
    const a = el('a', {href: URL.createObjectURL(new Blob([bytes])), download: 'figure.' + kind})
    a.click()
    setTimeout(() => URL.revokeObjectURL(a.href), 5000)
  })
  box.dataset.key = 'f' + Math.random().toString(36).slice(2)
  go.onclick = run
  area.oninput = paint
  area.onkeydown = (e) => {
    if (e.key === 'Enter' && (e.ctrlKey || e.metaKey || e.shiftKey)) { e.preventDefault(); run() }
    if (e.key === 'Tab' && !e.shiftKey) { e.preventDefault(); document.execCommand('insertText', false, '    ') }
    if (e.key === 'Escape') area.blur()
  }
  // A figure drawn here follows the page's palette by being drawn again
  document.addEventListener('palette', ({detail}) => {
    area.value = area.value.replace(/palette = '\w+'/g, `palette = '${detail}'`)
    paint()
    if (drawn) run()
  })
  paint()
  box.classList.add('open')
  box.replaceChildren(el('div', {className: 'editor'}, el('pre', {}, shown), area), el('div', {className: 'bar'}, go, ...saves, state), trouble)
  return {run, set: (code) => { area.value = code; paint() }, focus: () => area.focus({preventScroll: true})}
}

document.addEventListener('click', (e) => {
  const b = e.target.closest('button')
  if (!b) return
  const box = b.closest('.code')
  if (b.dataset.set) choose(b.dataset.set)
  if (b.matches('.theme')) {
    fade(() => { root.classList.toggle('dark'); keep('theme', root.classList.contains('dark') ? 'dark' : 'light'); dress() })
  }
  if (b.matches('.copy')) navigator.clipboard.writeText(own(box.dataset.code)).then(() => { b.textContent = 'Copied'; setTimeout(() => { b.textContent = 'Copy' }, 1400) })
  if (b.matches('.edit')) {
    const made = editor(box, box.previousElementSibling.closest('figure'), own(box.dataset.code))
    made.focus()
    made.run()
  }
})
$$('[role=radiogroup]').forEach((g) => g.addEventListener('keydown', (e) => {
  const step = {ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1}[e.key]
  if (!step) return
  e.preventDefault()
  const all = $$('[data-set]', g), next = all[(all.findIndex((b) => b.dataset.set === root.dataset.palette) + step + all.length) % all.length]
  next.focus()
  choose(next.dataset.set)
}))

// Search: titles first, then headings, then text
const box = $('.find input'), list = $('.found')
let index
async function find() {
  index ??= fetch(up + 'search.json').then((r) => r.json())
  const asked = box.value.trim().toLowerCase(), words = asked.split(/\s+/)
  if (!asked) { list.hidden = true; return }
  // Box plot is found by boxplot too
  const joined = (v) => v.toLowerCase().replace(/[\s-]/g, '')
  const score = ({t, h, x}) => h.length && joined(t) === joined(asked) ? 99 : words.reduce((sum, w) => {
    const title = t.toLowerCase(), at = title.indexOf(w)
    const s = title === asked || title.split('.')[1] === asked ? 60 : at === 0 || title.split('.')[1]?.startsWith(w) ? 30 : at > 0 ? 18 : h.some((v) => v.toLowerCase().includes(w)) ? 9 : x.toLowerCase().includes(w) ? 2 : -999
    return sum + s
  }, h.length ? 4 : 0)
  const hits = (await index).map((p) => [score(p), p]).filter(([s]) => s > 0).sort((a, b) => b[0] - a[0]).slice(0, 9)
  list.replaceChildren(...(hits.length ? hits.map(([, p], i) => {
    const at = p.x.toLowerCase().indexOf(words[0])
    return el('a', {href: up + p.u, className: i ? '' : 'on'}, p.t, el('small', {textContent: [p.g, at >= 0 ? p.x.slice(Math.max(0, at - 30), at + 90) : p.x.slice(0, 110)].filter(Boolean).join(' · ')}))
  }) : [el('p', {textContent: 'Nothing found'})]))
  list.hidden = false
}
box.oninput = find
box.onfocus = find
box.onkeydown = (e) => {
  const all = $$('a', list), on = all.findIndex((a) => a.classList.contains('on'))
  if (e.key === 'Enter' && all[on]) location.href = all[on].href
  if (e.key === 'Escape') { list.hidden = true; box.blur() }
  const step = {ArrowDown: 1, ArrowUp: -1}[e.key]
  if (step && all.length) { e.preventDefault(); all[on].classList.remove('on'); all[(on + step + all.length) % all.length].classList.add('on') }
}
document.addEventListener('click', (e) => { if (!e.target.closest('.find')) list.hidden = true })
document.addEventListener('keydown', (e) => { if (e.key === '/' && !e.target.closest('input, textarea')) { e.preventDefault(); box.focus() } })

// The playground: an example to start from, its code, and its figure
const play = $('.play')
if (play) fetch(up + 'examples.json').then((r) => r.json()).then((examples) => {
  // The home page shows its figures without their code
  examples = examples.filter((e) => !/matplotlib|seaborn/.test(e.code) && e.page !== 'index')
  const figure = el('figure', {className: 'vc'}), code = el('div', {className: 'code'}), pick = el('select', {ariaLabel: 'Example'})
  const groups = {}
  examples.forEach((e) => {
    if (!groups[e.page]) pick.append(groups[e.page] = el('optgroup', {label: e.title}))
    groups[e.page].append(el('option', {value: e.id, textContent: e.part || e.title}))
  })
  const first = examples.find((e) => e.id === location.hash.slice(1)) || examples.find((e) => e.id === 'charts-ridgeline-1') || examples[0]
  play.append(el('div', {}, pick, code), figure)
  const made = editor(code, figure, own(first.code))
  const picture = (e) => {
    figure.dataset.figure = `${up}figures/${e.id}`
    figure.dataset.near = ''
    delete figure.dataset.own
    fetched(`${up}figures/${e.id}-${root.dataset.palette}.svg`).then((svg) => show(figure, svg))
  }
  pick.value = first.id
  picture(first)
  pick.onchange = () => { const e = examples.find((x) => x.id === pick.value); history.replaceState(null, '', '#' + e.id); made.set(own(e.code)); picture(e) }
})

$$('.wipe').forEach((w) => { $('input', w).oninput = (e) => w.style.setProperty('--at', e.target.value + '%') })
$$('figure[data-figure]').forEach((f) => { place(f); near.observe(f) })
if (innerWidth < 992) $$('aside details').forEach((d) => { d.open = false })
$('aside [aria-current]')?.scrollIntoView({block: 'nearest'})
dress()
