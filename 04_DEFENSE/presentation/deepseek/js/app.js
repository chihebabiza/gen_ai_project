/* ============================================================
   Quran QA Presentation — navigation, charts, notes
   ============================================================ */
(function () {
  "use strict";

  const slides = Array.from(document.querySelectorAll(".slide"));
  const visible = slides.filter((s) => s.dataset.hidden !== "true");
  const hiddenSlides = slides.filter((s) => s.dataset.hidden === "true");
  let idx = 0;
  let charts = {};

  // ---------- DOTS ----------
  const dotsEl = document.getElementById("dots");
  visible.forEach((s, i) => {
    const b = document.createElement("button");
    b.className = "dot" + (i === 0 ? " active" : "");
    b.title = "Slide " + (i + 1);
    b.addEventListener("click", () => go(i));
    dotsEl.appendChild(b);
  });
  hiddenSlides.forEach((s, i) => {
    const b = document.createElement("button");
    b.className = "dot qa-dot";
    b.title = "Q&A backup";
    b.addEventListener("click", () => showRaw(s));
    dotsEl.appendChild(b);
  });

  // ---------- NAV ----------
  function go(i) {
    if (i < 0 || i >= visible.length) return;
    visible[idx].classList.remove("active");
    idx = i;
    visible[idx].classList.add("active");
    updateUI();
    if (idx === 8) animateCounters();
    buildCharts();
  }

  function showRaw(slide) {
    visible.forEach((s) => s.classList.remove("active"));
    slide.classList.add("active");
    slide.scrollTop = 0;
  }

  function next() {
    go(Math.min(idx + 1, visible.length - 1));
  }
  function prev() {
    go(Math.max(idx - 1, 0));
  }

  function updateUI() {
    const pct = ((idx + 1) / visible.length) * 100;
    document.getElementById("progressBar").style.width = pct + "%";
    document.querySelectorAll(".dot").forEach((d, i) => {
      d.classList.toggle("active", i === idx);
    });
    document.getElementById("notesSlideNum").textContent = idx + 1;
    renderNotes();
  }

  // ---------- KEYBOARD ----------
  document.addEventListener("keydown", (e) => {
    if (e.target.tagName === "INPUT" || e.target.tagName === "TEXTAREA") return;
    switch (e.key) {
      case "ArrowRight":
      case "PageDown":
      case " ":
        e.preventDefault();
        next();
        break;
      case "ArrowLeft":
      case "PageUp":
        e.preventDefault();
        prev();
        break;
      case "Home":
        e.preventDefault();
        go(0);
        break;
      case "End":
        e.preventDefault();
        go(visible.length - 1);
        break;
      case "n":
      case "N":
        toggleNotes();
        break;
      case "o":
      case "O":
        toggleOverview();
        break;
      case "f":
      case "F":
        toggleFull();
        break;
      case "p":
      case "P":
        window.print();
        break;
      case "q":
      case "Q":
        hiddenSlides[0] && showRaw(hiddenSlides[0]);
        break;
      case "?":
        toggleHelp();
        break;
      case "Escape":
        closeAll();
        break;
    }
  });

  // ---------- TOUCH ----------
  let tx = 0;
  document.addEventListener("touchstart", (e) => (tx = e.touches[0].clientX), {
    passive: true,
  });
  document.addEventListener(
    "touchend",
    (e) => {
      const dx = e.changedTouches[0].clientX - tx;
      if (Math.abs(dx) > 60) dx < 0 ? next() : prev();
    },
    { passive: true },
  );

  // ---------- NOTES ----------
  const notesEl = document.getElementById("notes");
  const notesBody = document.getElementById("notesBody");
  function renderNotes() {
    const n = window.SPEAKER_NOTES[idx + 1];
    notesBody.innerHTML = n || '<p class="muted">No notes for this slide.</p>';
  }
  function toggleNotes() {
    notesEl.classList.toggle("open");
    notesEl.setAttribute("aria-hidden", !notesEl.classList.contains("open"));
  }
  document.getElementById("btn-notes").addEventListener("click", toggleNotes);
  document.getElementById("notesClose").addEventListener("click", toggleNotes);

  // ---------- HELP ----------
  const help = document.getElementById("helpOverlay");
  function toggleHelp() {
    help.classList.toggle("open");
  }
  document.getElementById("btn-help").addEventListener("click", toggleHelp);
  document.getElementById("helpClose").addEventListener("click", toggleHelp);

  // ---------- OVERVIEW ----------
  const ov = document.getElementById("overview");
  const ovGrid = document.getElementById("overviewGrid");
  visible.forEach((s, i) => {
    const t = s.querySelector("h1, h2");
    const item = document.createElement("div");
    item.className = "ov-item";
    item.innerHTML = `<div class="ov-num">Slide ${i + 1}</div><div class="ov-title">${t ? t.textContent : "Slide"}</div>`;
    item.addEventListener("click", () => {
      ov.classList.remove("open");
      go(i);
    });
    ovGrid.appendChild(item);
  });
  hiddenSlides.forEach((s) => {
    const t = s.querySelector("h2");
    const item = document.createElement("div");
    item.className = "ov-item qa-item";
    item.innerHTML = `<div class="ov-num">Backup</div><div class="ov-title">${t ? t.textContent : "Q&A"}</div>`;
    item.addEventListener("click", () => {
      ov.classList.remove("open");
      showRaw(s);
    });
    ovGrid.appendChild(item);
  });
  function toggleOverview() {
    ov.classList.toggle("open");
  }
  document
    .getElementById("btn-overview")
    .addEventListener("click", toggleOverview);
  document.getElementById("ovClose").addEventListener("click", toggleOverview);

  // ---------- FULLSCREEN ----------
  function toggleFull() {
    if (!document.fullscreenElement)
      document.documentElement.requestFullscreen();
    else document.exitFullscreen();
  }
  document.getElementById("btn-full").addEventListener("click", toggleFull);

  function closeAll() {
    notesEl.classList.remove("open");
    help.classList.remove("open");
    ov.classList.remove("open");
  }

  // ---------- COUNTERS ----------
  function animateCounters() {
    document.querySelectorAll(".count").forEach((el) => {
      const from = parseFloat(el.dataset.from);
      const to = parseFloat(el.dataset.to);
      const dur = 900;
      const start = performance.now();
      const decimals = (to.toString().split(".")[1] || "").length;
      function tick(now) {
        const t = Math.min((now - start) / dur, 1);
        const eased = 1 - Math.pow(1 - t, 3);
        el.textContent = (from + (to - from) * eased).toFixed(decimals);
        if (t < 1) requestAnimationFrame(tick);
      }
      requestAnimationFrame(tick);
    });
  }

  // ---------- CHARTS ----------
  function buildCharts() {
    if (idx === 8) buildArabicChart();
    if (idx === 9) buildE2EChart();
  }

  function buildArabicChart() {
    const cv = document.getElementById("chartArabic");
    if (!cv || charts.ar) return;
    const d = window.QA_DATA.arabicAblation;
    charts.ar = new Chart(cv, {
      type: "bar",
      data: {
        labels: d.labels,
        datasets: [
          {
            label: "Hit@5",
            data: d.hit5,
            backgroundColor: "#0f5e63",
            borderRadius: 6,
          },
          {
            label: "MRR@5",
            data: d.mrr5,
            backgroundColor: "#c9a227",
            borderRadius: 6,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        animation: { duration: 1000, easing: "easeOutCubic" },
        scales: {
          y: {
            beginAtZero: true,
            max: 1,
            ticks: { font: { size: 12 } },
            grid: { color: "rgba(15,94,99,.08)" },
          },
          x: {
            ticks: { font: { size: 12, weight: "600" } },
            grid: { display: false },
          },
        },
        plugins: {
          legend: {
            position: "top",
            labels: { font: { size: 13, weight: "600" } },
          },
          tooltip: {
            callbacks: {
              label: (c) => c.dataset.label + ": " + c.raw.toFixed(3),
            },
          },
        },
      },
    });
  }

  function buildE2EChart() {
    const cv = document.getElementById("chartE2E");
    if (!cv || charts.e2e) return;
    const d = window.QA_DATA.e2e;
    charts.e2e = new Chart(cv, {
      type: "bar",
      data: {
        labels: d.labels,
        datasets: [
          {
            label: "Hit@5",
            data: d.hit5,
            backgroundColor: "#0f5e63",
            borderRadius: 4,
          },
          {
            label: "Verse Acc.",
            data: d.verseAcc,
            backgroundColor: "#c9a227",
            borderRadius: 4,
          },
          {
            label: "Cit. Prec.",
            data: d.citPrec,
            backgroundColor: "#b8443b",
            borderRadius: 4,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        animation: { duration: 1000, easing: "easeOutCubic" },
        scales: {
          y: {
            beginAtZero: true,
            max: 1,
            ticks: { font: { size: 11 } },
            grid: { color: "rgba(15,94,99,.08)" },
          },
          x: {
            ticks: { font: { size: 11, weight: "600" } },
            grid: { display: false },
          },
        },
        plugins: {
          legend: {
            position: "top",
            labels: { font: { size: 12, weight: "600" } },
          },
          tooltip: {
            callbacks: {
              label: (c) => c.dataset.label + ": " + c.raw.toFixed(3),
            },
          },
        },
      },
    });
  }

  // ---------- INIT ----------
  visible[0].classList.add("active");
  updateUI();
})();
