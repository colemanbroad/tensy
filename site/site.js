// Types on hover, marks for an index, the search and the menu on small screens.
{
const $ = id => document.getElementById(id)
const up = document.currentScript.dataset.up
const tips = JSON.parse($("ui-tips").textContent)
const tip = $("ui-tip")

// ---- types ----

const add = (parent, tag, text) => {
  const e = document.createElement(tag)
  e.textContent = text
  parent.append(e)
  return e
}

const show = name => {
  const [code, rest] = tips[name.dataset.h]
  tip.replaceChildren()
  add(tip, "pre", code)
  for (const line of rest.split("\n")) if (line) add(tip, "p", line)
  tip.hidden = false
  const at = name.getBoundingClientRect(), box = tip.getBoundingClientRect()
  const below = at.bottom + 6 + box.height < innerHeight || at.top < box.height + 6
  tip.style.left = Math.max(8, Math.min(at.left, innerWidth - box.width - 8)) + scrollX + "px"
  tip.style.top = (below ? at.bottom + 6 : at.top - box.height - 6) + scrollY + "px"
  if (!name.matches(".ix")) return
  for (const x of (name.closest(".d") || name.closest("code")).querySelectorAll(".ix"))
    x.classList.toggle("same", x.textContent === name.textContent)
}

const hide = () => {
  tip.hidden = true
  for (const x of document.querySelectorAll(".same")) x.classList.remove("same")
}

document.addEventListener("pointerover", e => {
  if (e.target.closest("#ui-tip")) return
  hide()
  const name = e.target.closest("[data-h]")
  if (name) show(name)
})
document.addEventListener("focusin", e => { hide(); if (e.target.matches("[data-h]")) show(e.target) })

// ---- copy ----

for (const pre of document.querySelectorAll("article pre")) {
  const box = document.createElement("div")
  box.className = "box"
  pre.replaceWith(box)
  const copy = document.createElement("button")
  copy.type = "button"
  copy.className = "copy"
  copy.textContent = "Copy"
  copy.onclick = async () => {
    await navigator.clipboard.writeText(pre.textContent.replace(/^\$ /, ""))
    copy.textContent = "Copied"
    setTimeout(() => copy.textContent = "Copy", 1500)
  }
  box.append(pre, copy)
}

// ---- search ----

const search = $("ui-search"), query = $("ui-query"), results = $("ui-results")

// Names that start with the words come first, then names that contain them, then texts.
const score = ([name, detail, , text], words) => {
  const low = name.toLowerCase(), all = (name + " " + detail + " " + text).toLowerCase()
  if (!words.every(w => all.includes(w))) return 0
  if (low === words.join(" ")) return 5
  if (low.startsWith(words[0])) return 4
  if (words.every(w => low.includes(w))) return 3
  return words.every(w => detail.toLowerCase().includes(w)) ? 2 : 1
}

const list = () => {
  const words = query.value.toLowerCase().split(/\s+/).filter(Boolean)
  results.replaceChildren()
  if (!words.length || typeof FOUND === "undefined") return
  const best = FOUND.map(x => [score(x, words), x]).filter(x => x[0]).sort((a, b) => b[0] - a[0]).slice(0, 12)
  for (const [rank, [name, detail, address, text]] of best) {
    const a = add(add(results, "li", ""), "a", "")
    a.href = up + address
    add(a, "b", name)
    const at = Math.max(0, text.toLowerCase().indexOf(words[0]) - 40)
    add(a, "span", rank === 1 ? (at ? "…" : "") + text.slice(at, at + 110) : detail || text.slice(0, 110))
  }
  if (!best.length) add(results, "li", "Nothing found")
  results.querySelector("a")?.classList.add("on")
}

const find = () => {
  if (typeof FOUND === "undefined") {
    const script = document.createElement("script")
    script.src = up + "search.js"
    script.onload = list
    document.head.append(script)
  }
  hide()
  search.showModal()
  query.select()
}

$("ui-find").onclick = find
query.oninput = list
search.onclick = e => { if (e.target === search || e.target.closest("a")) search.close() }
query.onkeydown = e => {
  const all = [...results.querySelectorAll("a")], at = all.findIndex(a => a.matches(".on"))
  if (e.key === "Enter") all[at]?.click()
  if (e.key !== "ArrowDown" && e.key !== "ArrowUp" || !all.length) return
  e.preventDefault()
  const next = all[(at + (e.key === "ArrowDown" ? 1 : -1) + all.length) % all.length]
  all[at]?.classList.remove("on")
  next.classList.add("on")
  next.scrollIntoView({block: "nearest"})
}
document.addEventListener("keydown", e => {
  if (e.key === "Escape") hide()
  const typing = e.target.matches("input, textarea")
  if (e.key === "/" && !typing || e.key === "k" && (e.metaKey || e.ctrlKey)) { e.preventDefault(); find() }
})

// ---- menu ----

const menu = $("ui-menu"), open = $("ui-open")
if (menu) {
  open.onclick = () => open.setAttribute("aria-expanded", menu.classList.toggle("shown"))
  const here = menu.querySelector("[aria-current=page]")
  if (here && menu.scrollHeight > menu.clientHeight) menu.scrollTop = here.offsetTop - menu.clientHeight / 3

  // Mark the section that is being read.
  const heads = [...document.querySelectorAll("article h2[id]")]
  const mark = () => {
    const now = heads.findLast(h => h.getBoundingClientRect().top < 120)
    for (const a of menu.querySelectorAll("ul ul a[href^='#']"))
      a.toggleAttribute("aria-current", !!now && a.hash === "#" + now.id)
  }
  addEventListener("scroll", mark, {passive: true})
  mark()
}
}
