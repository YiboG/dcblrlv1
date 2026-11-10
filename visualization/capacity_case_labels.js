(() => {
  const capacityCase = window.DECK_VIS_CAPACITY_CASE;
  const run = capacityCase?.runs?.[0];
  if (!run) return;

  const label = "12\u67b6\u56de\u6536\u95e8\u7981\u89c1\u8bc1";
  run.label = label;
  if (run.schedule) run.schedule.termination_kind = "recovery_preflight_passed";
  if (run.solver) run.solver.label = label;
  if (run.schedule?.solver) run.schedule.solver.label = label;
})();
