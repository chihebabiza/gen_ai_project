(() => {
  const slides = Array.from(document.querySelectorAll(".slide"));
  const counterEl = document.getElementById("slideCounter");
  const progressBar = document.getElementById("progressBar");
  const prevBtn = document.getElementById("prevBtn");
  const nextBtn = document.getElementById("nextBtn");
  const notesBtn = document.getElementById("notesBtn");
  const notesDrawer = document.getElementById("notesDrawer");
  const notesContent = document.getElementById("notesContent");
  const closeNotesBtn = document.getElementById("closeNotesBtn");
  const overviewBtn = document.getElementById("overviewBtn");
  const overviewModal = document.getElementById("overviewModal");
  const overviewGrid = document.getElementById("overviewGrid");
  const closeOverviewBtn = document.getElementById("closeOverviewBtn");
  const themeBtn = document.getElementById("themeBtn");
  const printBtn = document.getElementById("printBtn");
  const fullscreenBtn = document.getElementById("fullscreenBtn");
  const deck = document.getElementById("deck");

  let current = 0;

  function updateUI() {
    slides.forEach((s, idx) => s.classList.toggle("active", idx === current));
    counterEl.textContent = `${current + 1} / ${slides.length}`;
    progressBar.style.width = `${((current + 1) / slides.length) * 100}%`;
    prevBtn.disabled = current === 0;
    nextBtn.disabled = current === slides.length - 1;
    notesContent.textContent = slides[current].dataset.notes || "No speaker notes for this slide.";
    renderOverview();
  }

  function goTo(index) {
    current = Math.max(0, Math.min(slides.length - 1, index));
    updateUI();
  }

  function next() { if (current < slides.length - 1) goTo(current + 1); }
  function prev() { if (current > 0) goTo(current - 1); }

  function renderOverview() {
    overviewGrid.innerHTML = slides.map((s, idx) => {
      const title = (s.querySelector("h1, h2") || { textContent: `Slide ${idx + 1}` }).textContent;
      return `<button class="thumb ${idx === current ? "current" : ""}" data-idx="${idx}">
        <small>Slide ${idx + 1}</small><strong>${title}</strong></button>`;
    }).join("");
    overviewGrid.querySelectorAll(".thumb").forEach(btn => {
      btn.addEventListener("click", () => {
        goTo(Number(btn.dataset.idx));
        toggleOverview(false);
      });
    });
  }

  function toggleNotes(force) {
    const open = typeof force === "boolean" ? force : !notesDrawer.classList.contains("open");
    notesDrawer.classList.toggle("open", open);
    notesDrawer.setAttribute("aria-hidden", String(!open));
  }

  function toggleOverview(force) {
    const open = typeof force === "boolean" ? force : !overviewModal.classList.contains("open");
    overviewModal.classList.toggle("open", open);
    overviewModal.setAttribute("aria-hidden", String(!open));
  }

  function toggleTheme() {
    const html = document.documentElement;
    const nextTheme = html.getAttribute("data-theme") === "dark" ? "light" : "dark";
    html.setAttribute("data-theme", nextTheme);
  }

  function toggleFullscreen() {
    if (!document.fullscreenElement) {
      document.documentElement.requestFullscreen().catch(() => {});
    } else {
      document.exitFullscreen().catch(() => {});
    }
  }

  prevBtn.addEventListener("click", prev);
  nextBtn.addEventListener("click", next);
  notesBtn.addEventListener("click", () => toggleNotes());
  closeNotesBtn.addEventListener("click", () => toggleNotes(false));
  overviewBtn.addEventListener("click", () => toggleOverview());
  closeOverviewBtn.addEventListener("click", () => toggleOverview(false));
  themeBtn.addEventListener("click", toggleTheme);
  printBtn.addEventListener("click", () => window.print());
  fullscreenBtn.addEventListener("click", toggleFullscreen);

  document.addEventListener("keydown", (e) => {
    if (e.key === "ArrowRight" || e.key === " ") { e.preventDefault(); next(); }
    else if (e.key === "ArrowLeft") { e.preventDefault(); prev(); }
    else if (e.key.toLowerCase() === "n") { toggleNotes(); }
    else if (e.key.toLowerCase() === "g") { toggleOverview(); }
    else if (e.key.toLowerCase() === "t") { toggleTheme(); }
    else if (e.key.toLowerCase() === "f") { toggleFullscreen(); }
    else if (e.key === "Escape") { toggleOverview(false); toggleNotes(false); }
  });

  // Touch swipe support
  let touchStartX = 0;
  deck.addEventListener("touchstart", (e) => { touchStartX = e.changedTouches[0].screenX; }, { passive: true });
  deck.addEventListener("touchend", (e) => {
    const dx = e.changedTouches[0].screenX - touchStartX;
    if (dx < -50) next();
    else if (dx > 50) prev();
  }, { passive: true });

  updateUI();
})();
