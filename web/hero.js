// Fills the hero panel and runs its animations.

const HEADLINE = "Find out what is making your plant sick"
const THIN = 200
const BOLD = 800
const SECONDS_TO_GROW = 3.5

const started = new WeakMap() // panels that are already running

export default function ({ data, parentElement, setTriggerValue }) {
  const find = (selector) => parentElement.querySelector(selector)

  find("#check").onclick = scrollToScanner
  find("#sample").onclick = () => {
    setTriggerValue("sample", true)
    scrollToScanner()
  }
  if (started.has(parentElement)) return started.get(parentElement)

  const calm = matchMedia("(prefers-reduced-motion: reduce)").matches
  writeHeadline(find(".headline"))
  showNumbers(find(".numbers"), data.numbers, calm)
  showScans(find, data.scans)
  const stopVeins = growVeins(find(".veins"), find(".hero"), calm)

  const cleanUp = () => {
    stopVeins()
    started.delete(parentElement) // so the panel can start again if Streamlit brings it back
  }
  started.set(parentElement, cleanUp)
  return cleanUp
}

function scrollToScanner() {
  document.querySelector(".st-key-scanner")?.scrollIntoView({ behavior: "smooth", block: "start" })
}

function writeHeadline(heading) {
  const words = HEADLINE.split(" ")
  heading.replaceChildren()
  words.forEach((word, i) => {
    const span = document.createElement("span")
    span.textContent = word
    span.style.setProperty("--i", i)
    span.style.setProperty("--weight", THIN + ((BOLD - THIN) * i) / (words.length - 1))
    heading.append(span, " ")
  })
}

function showNumbers(list, numbers, calm) {
  list.replaceChildren()
  for (const { label, value, decimals, unit } of numbers) {
    const row = document.createElement("div")
    const term = document.createElement("dt")
    const number = document.createElement("dd")
    term.textContent = label
    row.append(term, number)
    list.append(row)

    const write = (current) => {
      const options = { minimumFractionDigits: decimals, maximumFractionDigits: decimals }
      number.textContent = current.toLocaleString("en", options) + unit
    }
    calm ? write(value) : countUp(value, write)
  }
}

function countUp(target, write) {
  const start = performance.now()
  const step = (now) => {
    const progress = Math.min((now - start) / 1800, 1)
    write(target * (1 - (1 - progress) ** 4))
    if (progress < 1) requestAnimationFrame(step)
  }
  requestAnimationFrame(step)
}

function showScans(find, scans) {
  let current = 0
  const show = () => {
    const scan = scans[current]
    find(".leaf").src = scan.photo
    find(".leaf").alt = `Leaf photo recognised as ${scan.name}`
    find(".heat").src = scan.heatmap
    find(".found").textContent = `${scan.name}, ${scan.confidence}`
  }
  show()

  // Every time the beam starts again, show the next leaf.
  find(".heat").onanimationiteration = () => {
    current = (current + 1) % scans.length
    show()
  }
  find("#pause").onclick = (event) => {
    const paused = find(".hero").classList.toggle("paused")
    event.target.textContent = paused ? "Play" : "Pause"
    event.target.setAttribute("aria-pressed", paused)
  }
}

// ---- Leaf veins that grow across the background ----

function growVeins(canvas, hero, calm) {
  const pen = canvas.getContext("2d")
  const veins = makeVeins()
  let frame = 0
  let growth = calm ? 1 : 0
  let last = 0
  let visible = true

  const draw = (now) => {
    const passed = last ? Math.min((now - last) / 1000, 0.1) : 0
    last = now
    const moving = !hero.classList.contains("paused")
    if (moving) growth += passed / SECONDS_TO_GROW

    const scale = Math.min(devicePixelRatio, 2)
    const { clientWidth: width, clientHeight: height } = canvas
    if (canvas.width !== Math.round(width * scale) || canvas.height !== Math.round(height * scale)) {
      canvas.width = Math.round(width * scale)
      canvas.height = Math.round(height * scale)
    }
    pen.setTransform(scale, 0, 0, scale, 0, 0)
    pen.clearRect(0, 0, width, height)
    for (const vein of veins) drawVein(pen, vein, growth, width, height, calm)
    if (!calm && visible) frame = requestAnimationFrame(draw)
  }

  // Rest while the panel is off the screen.
  const watcher = new IntersectionObserver(([entry]) => {
    visible = entry.isIntersecting
    cancelAnimationFrame(frame)
    last = 0
    if (visible) frame = requestAnimationFrame(draw)
  })
  watcher.observe(canvas)

  return () => {
    watcher.disconnect()
    cancelAnimationFrame(frame)
  }
}

// One main vein with side veins, each with smaller ones. Positions go from 0 to 1.
function makeVeins() {
  const main = curve([-0.05, 1.05], [0.35, 0.75], [1.05, -0.1])
  const veins = [{ points: main, start: 0, length: 0.6, width: 2.2 }]

  for (let i = 1; i < 12; i++) {
    const [x, y] = main[Math.round((i / 12) * (main.length - 1))]
    for (const side of [-1, 1]) {
      const reach = 0.42 * Math.sin((i / 12) * Math.PI) + 0.12
      const end = side < 0 ? [x - reach * 0.15, y - reach * 1.3] : [x + reach * 1.05, y + reach * 0.25]
      const middle = [(x + end[0]) / 2 + 0.03, (y + end[1]) / 2 - 0.02 * side]
      const branch = curve([x, y], middle, end)
      veins.push({ points: branch, start: 0.05 + i * 0.045, length: 0.35, width: 1.2 })

      for (const place of [0.4, 0.65]) {
        const [bx, by] = branch[Math.round(place * (branch.length - 1))]
        const tip = side < 0 ? [bx + reach * 0.3, by - reach * 0.35] : [bx + reach * 0.3, by - reach * 0.3]
        const twig = curve([bx, by], [(bx + tip[0]) / 2, by - 0.01], tip)
        veins.push({ points: twig, start: 0.2 + i * 0.045 + place * 0.2, length: 0.25, width: 0.7 })
      }
    }
  }
  return veins
}

function curve([x0, y0], [x1, y1], [x2, y2], steps = 40) {
  return Array.from({ length: steps + 1 }, (_, i) => {
    const t = i / steps
    const mix = (a, b, c) => (1 - t) ** 2 * a + 2 * (1 - t) * t * b + t ** 2 * c
    return [mix(x0, x1, x2), mix(y0, y1, y2)]
  })
}

function drawVein(pen, vein, growth, width, height, calm) {
  const grown = Math.min(Math.max((growth - vein.start) / vein.length, 0), 1)
  if (grown === 0) return
  const { points } = vein
  const count = Math.max(2, Math.round(grown * points.length))

  pen.beginPath()
  for (const [x, y] of points.slice(0, count)) pen.lineTo(x * width, y * height)
  pen.lineWidth = vein.width
  pen.strokeStyle = "rgb(150 205 160 / 0.3)"
  pen.stroke()

  // A drop of light travels along each finished vein.
  if (grown < 1 || calm || vein.width < 1) return
  const [x, y] = points[Math.floor(((growth * 0.35 + vein.start * 3) % 1) * points.length)]
  pen.beginPath()
  pen.arc(x * width, y * height, vein.width + 0.8, 0, Math.PI * 2)
  pen.fillStyle = "rgb(200 241 105 / 0.8)"
  pen.fill()
}
