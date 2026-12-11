// Single source of truth for charts + numbers
window.QA_DATA = {
  arabicAblation: {
    labels: ["dense_raw", "sparse_norm", "bm25_light", "hybrid_3way"],
    hit5: [0.42, 0.67, 0.75, 0.83],
    mrr5: [0.165, 0.6, 0.639, 0.767],
  },
  e2e: {
    labels: ["AR (17Q)", "EN (17Q)", "FR (17Q)", "Overall"],
    hit5: [0.833, 0.583, 0.667, 0.694],
    verseAcc: [0.75, 0.583, 0.667, 0.667],
    citPrec: [0.525, 0.463, 0.292, 0.419],
  },
};
