// Lets the user slide between the photo and the heatmap.

export default function ({ data, parentElement }) {
  const box = parentElement.querySelector(".compare")
  const slider = parentElement.querySelector("input")
  const photo = parentElement.querySelector(".photo")
  const move = (place) => box.style.setProperty("--place", `${place}%`)

  slider.oninput = () => move(slider.value)
  if (photo.src === data.photo) return // the same leaf: leave the line where the user put it

  photo.src = data.photo
  photo.alt = "The leaf photo that was checked"
  parentElement.querySelector(".heat").src = data.heatmap
  parentElement.querySelector(".heat").alt = data.description
  slider.value = 50
  move(50)

  // Slide across once to show what the line does.
  if (matchMedia("(prefers-reduced-motion: reduce)").matches) return
  const start = performance.now()
  const step = (now) => {
    const progress = Math.min((now - start) / 1400, 1)
    if (slider.value !== "50") return // the user has taken over
    move(100 - 50 * (1 - (1 - progress) ** 3))
    if (progress < 1) requestAnimationFrame(step)
  }
  requestAnimationFrame(step)
}
