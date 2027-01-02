// viscose in the reader's browser: Pyodide runs an example's code here, off the page's own thread, with the viscose
// that these docs describe. docs/build.py fills in Pyodide's version and the wheel's name
import { loadPyodide } from 'https://cdn.jsdelivr.net/pyodide/PYODIDE/full/pyodide.mjs'

const SITE = 'https://bojarlab.github.io/viscose/data/'
let ready, glycans, say = () => {}

async function start(base) {
  say('Starting Python')
  const py = await loadPyodide()
  say('Loading numpy and viscose')
  await py.loadPackage(['numpy', 'micropip'], {messageCallback: () => {}})
  py.globals.set('wheel', new URL('wheels/WHEEL', base).href)
  await py.runPythonAsync(`
import micropip
await micropip.install(wheel)
import contextlib, io, os, traceback
import viscose as vc
figures = {}
os.makedirs('/data', exist_ok = True)

def run(code, key):
    space, out = {'__name__': '__main__'}, io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        exec(compile(code, 'example.py', 'exec'), space)
    fig = space.get('fig') or next((v.figure for v in space.values() if isinstance(v, vc.Axes)), None)
    if isinstance(fig, vc.Figure):
        figures[key] = fig
        return fig.to_svg(themes = True, interactive = True, dark_when = 'html.dark'), out.getvalue()
    return None, out.getvalue() or 'The code drew no figure: give it the name fig'

def save(key, kind):
    figures[key].save('/figure.' + kind)
    return open('/figure.' + kind, 'rb').read()
`)
  return py
}

// A table that the code reads from the docs, or a picture that it opens by name, comes from this site, so it is there
// offline and in a preview too
async function data(py, code, base) {
  const tables = [...code.matchAll(/viscose\/data\/([\w.]+)/g)].map((m) => ['/data/' + m[1], m[1]])
  const pictures = [...code.matchAll(/'(blot|control|cells)\.png'/g)].map((m) => [`${m[1]}.png`, `${m[1]}.png`])
  for (const [path, name] of [...tables, ...pictures]) {
    if (py.FS.analyzePath(path).exists) continue
    const r = await fetch(new URL('data/' + name, base))
    if (!r.ok) throw new Error(`The docs have no ${name}`)
    py.FS.writeFile(path, new Uint8Array(await r.arrayBuffer()))
  }
  return code.replaceAll(SITE, '/data/')
}

onmessage = async ({data: {id, code, key, save, base}}) => {
  say = (state) => postMessage({id, state})
  try {
    const py = await (ready ??= start(base).catch((e) => { ready = null; throw e }))
    if (save) {
      say('Saving')
      const made = py.globals.get('save')(key, save), bytes = made.toJs()
      made.destroy()
      return postMessage({id, result: {bytes}})
    }
    await py.loadPackagesFromImports(code, {messageCallback: () => say('Loading the packages that the code imports')})
    if (/glyph|snfg/.test(code)) {
      say('Loading glycowork, which draws the glycans')
      await (glycans ??= (async () => {
        await py.loadPackage(['pandas', 'scipy', 'networkx'], {messageCallback: () => {}})
        // Without its requirements, which are all here, as a release of viscose can be newer than glycowork's asks for
        await py.runPythonAsync("await micropip.install('glycowork', deps = False)\nimport glycowork.motif.draw")
      })())
    }
    const mine = await data(py, code, base)
    say('Drawing')
    const made = py.globals.get('run')(mine, key), [svg, out] = made.toJs()
    made.destroy()
    postMessage({id, result: {svg, out}})
  } catch (e) {
    // The lines of the traceback that are about the reader's own code
    const lines = String(e.message || e).trim().split('\n'), at = lines.findIndex((l) => l.includes('example.py'))
    postMessage({id, error: (at < 0 ? lines.slice(-1) : [lines[at].trim().replace('File "example.py", ', '').replace(/, in <module>/, ''), lines[lines.length - 1]]).join('\n')})
  }
}
