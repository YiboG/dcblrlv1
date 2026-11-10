(function () {
  "use strict";

  const benchmark = (() => {
    const suite = window.DECK_VIS_BENCHMARK || null;
    const capacityCase = window.DECK_VIS_CAPACITY_CASE || null;
    if (!suite || !capacityCase) return suite;
    const retainedCases = (suite.cases || []).filter((item) => item.caseId !== capacityCase.caseId);
    return { ...suite, cases: [...retainedCases, capacityCase] };
  })();

  function benchmarkRunAvailable(run) {
    return Boolean((run?.available && run?.schedule) || run?.payload);
  }

  function benchmarkCaseAvailable(suiteCase) {
    return Boolean(suiteCase?.runs?.some((run) => benchmarkRunAvailable(run)));
  }

  function materializeBenchmarkRun(suiteCase, run) {
    if (suiteCase?.context && run?.schedule) return { ...suiteCase.context, schedule: run.schedule };
    return run?.payload || null;
  }

  function resolveBenchmarkSelection(source) {
    if (!source || !Array.isArray(source.cases) || !source.cases.length) return null;
    const params = new URLSearchParams(window.location.search);
    const defaultSelection = source.defaultSelection || {};
    const requestedCaseId = params.get("case") || params.get("caseId") || defaultSelection.caseId;
    const requestedCase = source.cases.find((item) => String(item.caseId) === String(requestedCaseId));
    const defaultCase = source.cases.find((item) => String(item.caseId) === String(defaultSelection.caseId));
    const suiteCase = [requestedCase, defaultCase, ...source.cases].find((item) => benchmarkCaseAvailable(item));
    if (!suiteCase) return null;
    const runs = Array.isArray(suiteCase.runs) ? suiteCase.runs : [];
    const requestedAlgorithm = params.get("algorithm") || defaultSelection.algorithm || source.evaluation?.ranking?.[0];
    const selectedRun = runs.find((item) => item.algorithm === requestedAlgorithm && benchmarkRunAvailable(item))
      || runs.find((item) => benchmarkRunAvailable(item))
      || null;
    return selectedRun ? { suiteCase, run: selectedRun } : null;
  }

  const benchmarkSelection = resolveBenchmarkSelection(benchmark);
  const data = benchmarkSelection
    ? materializeBenchmarkRun(benchmarkSelection.suiteCase, benchmarkSelection.run)
    : (!benchmark ? window.DECK_VIS_DATA : null);
  if (!data) {
    const message = benchmark
      ? "评测数据中没有可审查的方案载荷。"
      : '未找到 visualization/data.js。请先运行 <code>python -m deck_rl.cli export-vis</code>。';
    document.body.innerHTML = `<main style="padding:40px;color:#e9f4f5">${message}</main>`;
    return;
  }

  const NS = "http://www.w3.org/2000/svg";
  const $ = (selector) => document.querySelector(selector);
  const records = [...data.schedule.records].sort((a, b) => a.start_min - b.start_min || a.aircraft_id.localeCompare(b.aircraft_id));
  const makespan = Number(data.schedule.makespan_min ?? data.schedule.time_min ?? 0);
  const recoveryComplete = Number(data.schedule.recovery_completed_at_min ?? 0);
  const movementOps = new Set(["recovery_taxi", "relocate", "launch_taxi_and_takeoff"]);
  const configuredOperations = data.modelParameters?.supportEnabledOperations || [];
  const supportOps = new Set([
    ...configuredOperations.filter((operation) => !movementOps.has(operation)),
    ...records.map((record) => record.operation).filter((operation) => !movementOps.has(operation)),
  ]);
  const aircraftById = Object.fromEntries(data.aircraft.map((item) => [item.id, item]));
  const recordsByAircraft = Object.fromEntries(data.aircraft.map((item) => [item.id, []]));
  records.forEach((record) => (recordsByAircraft[record.aircraft_id] ||= []).push(record));

  const operationMeta = {
    recovery_taxi: { label: "回收滑行", short: "回收", color: "#42d3ec" },
    fuel: { label: "加油", short: "油", color: "#f5b454" },
    arm: { label: "挂弹", short: "挂", color: "#ff7a72" },
    disarm: { label: "卸弹", short: "卸", color: "#c996ff" },
    ins: { label: "惯导对准", short: "惯", color: "#51d3a2" },
    transfer: { label: "保障车调度", short: "保障车", color: "#8ab5c2" },
    relocate: { label: "调运", short: "调运", color: "#bd8cff" },
    launch_taxi_and_takeoff: { label: "滑行放飞", short: "放飞", color: "#55a7ff" },
  };
  function colorFor(name, saturation = 68, lightness = 62) {
    let hash = 2166136261;
    for (const character of String(name)) {
      hash ^= character.codePointAt(0);
      hash = Math.imul(hash, 16777619);
    }
    return `hsl(${Math.abs(hash) % 360} ${saturation}% ${lightness}%)`;
  }

  const operationNames = new Set([
    ...configuredOperations,
    ...records.map((record) => record.operation),
  ]);
  operationNames.forEach((operation) => {
    if (!operationMeta[operation]) {
      operationMeta[operation] = {
        label: operation,
        short: operation.length > 8 ? `${operation.slice(0, 7)}…` : operation,
        color: colorFor(operation),
      };
    }
  });
  const aircraftColors = { J15: "#5ad5f5", F35C: "#f4ad5d", E2C: "#68d6a7" };
  const aircraftColor = (typeName) => aircraftColors[typeName] || colorFor(typeName, 62, 65);
  const operationStyle = (operation) => operationMeta[operation] || {
    label: operation,
    short: operation,
    color: colorFor(operation),
  };
  const movementRecords = records.filter((record) => movementOps.has(record.operation));
  const relocationRecords = records.filter((record) => record.operation === "relocate");
  const firstLaunch = records.find((record) => record.operation === "launch_taxi_and_takeoff");
  const lastSupportEnd = Math.max(0, ...records.filter((record) => supportOps.has(record.operation)).map((record) => record.end_min));
  const firstLaunchTime = firstLaunch ? firstLaunch.start_min : makespan;
  const solver = data.schedule.solver || null;
  const deckYValues = data.deck.polygon.map((point) => point[1]);
  // The modelling document and legacy Matplotlib view use y-up coordinates;
  // SVG uses y-down screen coordinates, so every spatial layer is mirrored.
  const deckYMirror = Math.min(...deckYValues) + Math.max(...deckYValues);

  let currentTime = 0;
  let selectedAircraft = data.aircraft[0]?.id ?? null;
  let playing = false;
  let lastFrame = null;
  let viewMode = "process";

  const deckSvg = $("#deckSvg");
  const ganttSvg = $("#ganttSvg");
  const timeSlider = $("#timeSlider");
  const playButton = $("#playButton");
  const trailToggle = $("#trailToggle");
  const tooltip = $("#tooltip");

  function svg(tag, attributes = {}, text = null) {
    const element = document.createElementNS(NS, tag);
    Object.entries(attributes).forEach(([key, value]) => element.setAttribute(key, String(value)));
    if (text !== null) element.textContent = text;
    return element;
  }

  function formatMinutes(value, compact = false) {
    const totalSeconds = Math.max(0, Math.round(Number(value) * 60));
    const minutes = Math.floor(totalSeconds / 60);
    const seconds = totalSeconds % 60;
    return compact ? `${minutes}:${String(seconds).padStart(2, "0")}` : `T + ${String(minutes).padStart(2, "0")}:${String(seconds).padStart(2, "0")}`;
  }

  function fmt(value, digits = 1) {
    return Number(value).toFixed(digits);
  }

  function escapeHtml(value) {
    return String(value ?? "")
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;")
      .replaceAll("'", "&#039;");
  }

  function finiteNumber(value) {
    if (value === null || value === undefined || value === "") return null;
    const number = Number(value);
    return Number.isFinite(number) ? number : null;
  }

  function benchmarkAggregate(algorithm) {
    const aggregates = benchmark?.evaluation?.aggregates;
    if (Array.isArray(aggregates)) return aggregates.find((item) => item.algorithm === algorithm) || null;
    return aggregates?.[algorithm] || null;
  }

  function benchmarkPairwise(algorithm) {
    const pairwise = benchmark?.evaluation?.pairwiseVsBaseline;
    if (Array.isArray(pairwise)) return pairwise.find((item) => item.algorithm === algorithm) || null;
    return pairwise?.[algorithm] || null;
  }

  function deltaPresentation(run, baselineAlgorithm) {
    if (!run || run.algorithm === baselineAlgorithm) {
      return { text: "基线", detail: "当前算法是配对参照", tone: "tie", cellClass: "delta-tie" };
    }
    const delta = finiteNumber(run.deltaVsBaselineMin);
    if (delta === null) return { text: "—", detail: "双方未联合完成", tone: "tie", cellClass: "" };
    if (Math.abs(delta) <= 1e-6) return { text: "持平", detail: "与基线 makespan 相同", tone: "tie", cellClass: "delta-tie" };
    const digits = Math.abs(delta) < .01 ? 3 : 2;
    if (delta < 0) return { text: `优 ${fmt(Math.abs(delta), digits)} min`, detail: "负值表示完工更早", tone: "better", cellClass: "delta-better" };
    return { text: `劣 ${fmt(delta, digits)} min`, detail: "正值表示完工更晚", tone: "worse", cellClass: "delta-worse" };
  }

  function runStatusPresentation(run) {
    if (!run) return { text: "无结果", tone: "error" };
    if (run.terminationKind === "recovery_preflight_passed") {
      return { text: "回收门禁通过", tone: "success" };
    }
    if (!run.success || run.status !== "complete") {
      const failureLabels = {
        exception: "运行错误",
        environment_deadlock: "环境死锁",
        environment_max_time: "环境超时",
        evaluation_transition_budget: "环境步预算耗尽",
        solver_step_limit: "求解步数上限",
        solver_search_budget: "搜索预算耗尽",
        solver_no_candidate: "无候选动作",
        solver_incomplete: "未完成",
      };
      return { text: failureLabels[run.terminationKind] || run.status || "未完成", tone: "error" };
    }
    if (run.evaluationBudgetExhausted) return { text: "完成 · 环境预算耗尽", tone: "warning" };
    if (run.searchBudgetExhausted) return { text: "完成 · 搜索预算耗尽", tone: "warning" };
    return { text: "完成", tone: "success" };
  }

  function benchmarkBudgetPresentation(run) {
    if (run?.evaluationBudgetExhausted) return { text: "环境预算耗尽", tone: "warning" };
    if (run?.searchBudgetExhausted) return { text: "搜索预算耗尽", tone: "warning" };
    if (run?.terminationKind === "solver_step_limit") return { text: "求解步数上限", tone: "warning" };
    if (run?.budgetExhausted) return { text: "预算耗尽", tone: "warning" };
    return { text: "未耗尽", tone: "neutral" };
  }

  function navigateBenchmark(caseId, algorithm) {
    const url = new URL(window.location.href);
    url.searchParams.set("case", caseId);
    url.searchParams.delete("caseId");
    url.searchParams.set("algorithm", algorithm);
    window.location.assign(url.toString());
  }

  function renderBenchmarkPanel() {
    if (!benchmark || !benchmarkSelection) return;
    const panel = $("#benchmarkPanel");
    const suiteCase = benchmarkSelection.suiteCase;
    const selectedRun = benchmarkSelection.run;
    const evaluation = benchmark.evaluation || {};
    const baselineAlgorithm = evaluation.baselineAlgorithm || "heuristic";
    const ranking = Array.isArray(evaluation.ranking) ? evaluation.ranking : [];
    const cases = Array.isArray(benchmark.cases) ? benchmark.cases : [];
    const runs = Array.isArray(suiteCase.runs) ? suiteCase.runs : [];
    const rankOrder = new Map(ranking.map((algorithm, index) => [algorithm, index]));
    const orderedRuns = [...runs].sort((left, right) => {
      const leftRank = rankOrder.has(left.algorithm) ? rankOrder.get(left.algorithm) : Number.MAX_SAFE_INTEGER;
      const rightRank = rankOrder.has(right.algorithm) ? rankOrder.get(right.algorithm) : Number.MAX_SAFE_INTEGER;
      return leftRank - rightRank || left.algorithm.localeCompare(right.algorithm);
    });

    panel.hidden = false;
    const caseSelect = $("#benchmarkCaseSelect");
    caseSelect.innerHTML = "";
    cases.forEach((item) => {
      const option = document.createElement("option");
      option.value = item.caseId;
      const retryMark = item.requestedSeed !== undefined && Number(item.requestedSeed) !== Number(item.seed) ? " · 替换种子" : "";
      const unavailableMark = benchmarkCaseAvailable(item) ? "" : " · 无可回放方案";
      option.textContent = `场景 ${Number(item.caseIndex) + 1} · 回收 ${item.recoveryCount} 架 · seed ${item.seed}${retryMark}${unavailableMark}`;
      option.selected = String(item.caseId) === String(suiteCase.caseId);
      option.disabled = !benchmarkCaseAvailable(item);
      caseSelect.append(option);
    });

    const algorithmSelect = $("#benchmarkAlgorithmSelect");
    algorithmSelect.innerHTML = "";
    orderedRuns.forEach((run) => {
      const option = document.createElement("option");
      option.value = run.algorithm;
      const rank = ranking.indexOf(run.algorithm);
      option.textContent = `${rank >= 0 ? `#${rank + 1} ` : ""}${run.label || run.algorithm}${run.algorithm === baselineAlgorithm ? " · 基线" : ""}`;
      option.selected = run.algorithm === selectedRun.algorithm;
      option.disabled = !benchmarkRunAvailable(run);
      algorithmSelect.append(option);
    });

    caseSelect.addEventListener("change", () => {
      const nextCase = cases.find((item) => String(item.caseId) === caseSelect.value);
      const nextRuns = nextCase?.runs || [];
      const nextAlgorithm = nextRuns.some((run) => run.algorithm === selectedRun.algorithm && benchmarkRunAvailable(run))
        ? selectedRun.algorithm
        : nextRuns.find((run) => benchmarkRunAvailable(run))?.algorithm;
      if (nextAlgorithm) navigateBenchmark(caseSelect.value, nextAlgorithm);
      else caseSelect.value = suiteCase.caseId;
    });
    algorithmSelect.addEventListener("change", () => navigateBenchmark(suiteCase.caseId, algorithmSelect.value));

    const protocol = evaluation.protocol || {};
    const maxEnvSteps = protocol.maxEnvSteps ?? protocol.max_env_steps;
    $("#benchmarkSuiteMeta").textContent = `${cases.length} 个配对场景 · ${orderedRuns.length} 个算法 · 小样本烟雾基线${maxEnvSteps ? ` · 环境步上限 ${maxEnvSteps}` : ""}`;
    $("#benchmarkBaselineName").textContent = runs.find((run) => run.algorithm === baselineAlgorithm)?.label || baselineAlgorithm;

    const aggregate = benchmarkAggregate(selectedRun.algorithm) || {};
    const rank = finiteNumber(aggregate.rank) ?? (ranking.indexOf(selectedRun.algorithm) >= 0 ? ranking.indexOf(selectedRun.algorithm) + 1 : null);
    $("#benchmarkRank").textContent = rank === null ? "—" : `#${rank}`;
    $("#benchmarkRankDetail").textContent = `共 ${Math.max(ranking.length, orderedRuns.length)} 个算法`;
    const completed = finiteNumber(aggregate.completed ?? aggregate.completeCount);
    const aggregateRuns = finiteNumber(aggregate.runs ?? aggregate.runCount) ?? cases.length;
    const completionRate = finiteNumber(aggregate.completionRate ?? aggregate.completion_rate)
      ?? (completed !== null && aggregateRuns ? completed / aggregateRuns : null);
    $("#benchmarkCompletion").textContent = completionRate === null ? "—" : `${fmt(completionRate * 100, 1)}%`;
    $("#benchmarkCompletionDetail").textContent = completed === null ? "无汇总数据" : `${completed} / ${aggregateRuns} 个场景完成`;

    const delta = deltaPresentation(selectedRun, baselineAlgorithm);
    const deltaMetric = $("#benchmarkDeltaMetric");
    deltaMetric.dataset.tone = delta.tone;
    $("#benchmarkDelta").textContent = delta.text;
    $("#benchmarkDeltaDetail").textContent = delta.detail;

    const pairwise = benchmarkPairwise(selectedRun.algorithm);
    if (selectedRun.algorithm === baselineAlgorithm) {
      $("#benchmarkPairwise").textContent = "配对基准";
      $("#benchmarkPairwiseDetail").textContent = "其余算法均与此方案逐场景比较";
    } else if (pairwise) {
      $("#benchmarkPairwise").textContent = `${pairwise.wins ?? 0} / ${pairwise.ties ?? 0} / ${pairwise.losses ?? 0}`;
      const pairedCases = pairwise.pairedCases ?? pairwise.paired_cases ?? cases.length;
      $("#benchmarkPairwiseDetail").textContent = `共 ${pairedCases} 个配对场景`;
    } else {
      $("#benchmarkPairwise").textContent = "—";
      $("#benchmarkPairwiseDetail").textContent = "无配对汇总数据";
    }

    const status = runStatusPresentation(selectedRun);
    const notices = [];
    if (suiteCase.requestedSeed !== undefined && Number(suiteCase.requestedSeed) !== Number(suiteCase.seed)) {
      notices.push(`请求种子 ${suiteCase.requestedSeed} 无法物化，已使用 ${suiteCase.seed}`);
    }
    if (selectedRun.evaluationBudgetExhausted) notices.push("当前方案耗尽共享环境转移预算");
    if (selectedRun.searchBudgetExhausted) notices.push("当前方案已达到算法内部搜索预算，展示的是预算内保留的可行解");
    if (selectedRun.terminationKind && selectedRun.terminationKind !== "complete") notices.push(`终止类型 ${selectedRun.terminationKind}`);
    if (selectedRun.errorType) notices.push(`${selectedRun.errorType}${selectedRun.errorMessage ? `：${selectedRun.errorMessage}` : ""}`);
    notices.push(`场景指纹 ${String(suiteCase.scenarioFingerprint || "—").slice(0, 12)}…`);
    const notice = $("#benchmarkNotice");
    notice.textContent = notices.join("；");
    notice.dataset.tone = status.tone === "error" ? "error" : notices.length > 1 ? "warning" : "neutral";

    const statusIndicator = document.querySelector(".status-indicator");
    statusIndicator.dataset.tone = status.tone;
    $("#scenarioStatus").textContent = status.text;
    $("#scenarioName").textContent = `场景 ${Number(suiteCase.caseIndex) + 1} · 回收 ${suiteCase.recoveryCount} 架 · ${selectedRun.label || selectedRun.algorithm}`;

    const completedMakespans = runs
      .filter((run) => run.success)
      .map((run) => finiteNumber(run.makespanMin))
      .filter((value) => value !== null);
    const bestMakespan = completedMakespans.length ? Math.min(...completedMakespans) : null;
    const body = $("#benchmarkComparisonBody");
    body.innerHTML = orderedRuns.map((run) => {
      const runStatus = runStatusPresentation(run);
      const runDelta = deltaPresentation(run, baselineAlgorithm);
      const runBudget = benchmarkBudgetPresentation(run);
      const makespanValue = finiteNumber(run.makespanMin);
      const best = makespanValue !== null && bestMakespan !== null && Math.abs(makespanValue - bestMakespan) <= 1e-6;
      const environmentSteps = finiteNumber(run.environmentSteps);
      const environmentBudget = finiteNumber(run.environmentStepBudget);
      const relocateCount = finiteNumber(run.solutionMetrics?.relocateCount ?? run.solutionMetrics?.relocate_count);
      const movementDistance = finiteNumber(run.solutionMetrics?.movementDistanceM ?? run.solutionMetrics?.movement_distance_m);
      const overallRank = ranking.indexOf(run.algorithm);
      const selected = run.algorithm === selectedRun.algorithm;
      const failureDetail = run.errorType
        ? `${run.errorType}${run.errorMessage ? `：${run.errorMessage}` : ""}`
        : "";
      return `<tr class="${selected ? "selected" : ""}">
        <td class="algorithm-cell"><strong>${escapeHtml(run.label || run.algorithm)}</strong><small>${overallRank >= 0 ? `整体 #${overallRank + 1}` : "未排名"}${run.algorithm === baselineAlgorithm ? " · 配对基线" : ""}</small></td>
        <td><span class="run-status ${runStatus.tone}">${escapeHtml(runStatus.text)}</span>${failureDetail ? `<small class="failure-detail" title="${escapeHtml(failureDetail)}">${escapeHtml(run.errorType)}</small>` : ""}</td>
        <td class="${best ? "best-value" : ""}">${makespanValue === null ? "—" : `${fmt(makespanValue, 4)} min${best ? " · 最优" : ""}`}</td>
        <td class="${runDelta.cellClass}">${escapeHtml(runDelta.text)}</td>
        <td>${finiteNumber(run.wallTimeSec) === null ? "—" : `${fmt(run.wallTimeSec, 3)} s`}</td>
        <td>${environmentSteps === null ? "—" : `${environmentSteps}${environmentBudget === null ? "" : ` / ${environmentBudget}`}`}</td>
        <td>${relocateCount === null ? "—" : `${relocateCount} 段`}${movementDistance === null ? "" : ` / ${fmt(movementDistance, 1)} m`}</td>
        <td><span class="budget-state ${runBudget.tone}">${escapeHtml(runBudget.text)}</span></td>
        <td><button class="table-select" type="button" data-benchmark-algorithm="${escapeHtml(run.algorithm)}" ${selected || !benchmarkRunAvailable(run) ? "disabled" : ""}>${selected ? "当前" : benchmarkRunAvailable(run) ? "查看" : "不可用"}</button></td>
      </tr>`;
    }).join("") || '<tr><td colspan="9" class="empty-state">该场景没有算法运行结果</td></tr>';
    body.querySelectorAll("[data-benchmark-algorithm]").forEach((button) => button.addEventListener("click", () => {
      navigateBenchmark(suiteCase.caseId, button.dataset.benchmarkAlgorithm);
    }));
  }

  function pointsString(points) {
    return points.map((point) => `${point[0]},${point[1]}`).join(" ");
  }

  function screenY(y) {
    return deckYMirror - y;
  }

  function screenPoints(points) {
    return points.map((point) => [point[0], screenY(point[1])]);
  }

  function screenRelativePoints(points) {
    return points.map((point) => [point[0], -point[1]]);
  }

  function pathFor(record) {
    if (record.path && record.path.length >= 2) return record.path;
    if (record.origin && record.destination) return [[...record.origin, 0], [...record.destination, 0]];
    return [];
  }

  function interpolatePath(record, progress) {
    const path = pathFor(record);
    if (!path.length) return record.origin ? [...record.origin, 0] : null;
    if (path.length === 1) return path[0];
    const lengths = [];
    let total = 0;
    for (let index = 1; index < path.length; index += 1) {
      const length = Math.hypot(path[index][0] - path[index - 1][0], path[index][1] - path[index - 1][1]);
      lengths.push(length);
      total += length;
    }
    let target = Math.max(0, Math.min(1, progress)) * total;
    for (let index = 0; index < lengths.length; index += 1) {
      if (target <= lengths[index] || index === lengths.length - 1) {
        const local = lengths[index] ? target / lengths[index] : 0;
        const start = path[index];
        const end = path[index + 1];
        const heading = Math.atan2(end[1] - start[1], end[0] - start[0]) * 180 / Math.PI;
        return [
          start[0] + (end[0] - start[0]) * local,
          start[1] + (end[1] - start[1]) * local,
          Number.isFinite(heading) ? heading : Number(start[2] || 0),
        ];
      }
      target -= lengths[index];
    }
    return path[path.length - 1];
  }

  function aircraftStateAt(definition, time) {
    let pose = definition.initialPose ? [...definition.initialPose] : null;
    let site = definition.initialSite;
    let state = pose ? "parked" : "off_deck";
    let activeMovement = null;
    const ownRecords = recordsByAircraft[definition.id] || [];

    for (const record of ownRecords.filter((item) => movementOps.has(item.operation))) {
      if (time < record.start_min) break;
      if (time >= record.end_min) {
        if (record.operation === "launch_taxi_and_takeoff") {
          pose = null;
          site = null;
          state = "launched";
        } else {
          pose = record.destination ? [...record.destination, pathFor(record).at(-1)?.[2] || 0] : pose;
          site = record.target;
          state = "parked";
        }
      } else {
        activeMovement = record;
        const duration = Math.max(0.0001, record.end_min - record.start_min);
        pose = interpolatePath(record, (time - record.start_min) / duration);
        site = null;
        state = record.operation === "recovery_taxi" ? "recovering" : record.operation === "relocate" ? "relocating" : "launching";
        break;
      }
    }

    const activeTasks = ownRecords.filter((record) => supportOps.has(record.operation) && time >= record.start_min && time < record.end_min);
    if (activeTasks.length && state === "parked") state = "supporting";
    return { pose, site, state, activeMovement, activeTasks };
  }

  function phaseAt(time) {
    if (time <= recoveryComplete + 0.0001) return { name: "回收布列", code: "REC", color: "#42d3ec" };
    if (time < firstLaunchTime - 0.0001 && time <= lastSupportEnd + 0.0001) return { name: "原位保障", code: "SUP", color: "#f5b454" };
    if (time < makespan - 0.0001) return { name: "调运与放飞", code: "LCH", color: "#55a7ff" };
    return { name: "推演完成", code: "END", color: "#51d3a2" };
  }

  function addDeckBase() {
    deckSvg.innerHTML = "";
    const [minX, minY, maxX, maxY] = data.deck.boundsM;
    const margin = Math.max(5, Math.max(maxX - minX, maxY - minY) * .025);
    deckSvg.setAttribute(
      "viewBox",
      `${minX - margin} ${minY - margin} ${maxX - minX + margin * 2} ${maxY - minY + margin * 2}`,
    );
    deckSvg.setAttribute("preserveAspectRatio", "xMidYMid meet");

    const defs = svg("defs");
    const pattern = svg("pattern", { id: "deckGrid", width: 10, height: 10, patternUnits: "userSpaceOnUse" });
    pattern.append(svg("path", { d: "M 10 0 L 0 0 0 10", fill: "none", stroke: "#6d9aa7", "stroke-opacity": .13, "stroke-width": .25 }));
    defs.append(pattern);
    const glow = svg("filter", { id: "softGlow", x: "-50%", y: "-50%", width: "200%", height: "200%" });
    glow.append(svg("feGaussianBlur", { stdDeviation: 1.2, result: "blur" }));
    const merge = svg("feMerge");
    merge.append(svg("feMergeNode", { in: "blur" }));
    merge.append(svg("feMergeNode", { in: "SourceGraphic" }));
    glow.append(merge);
    defs.append(glow);
    const arrow = svg("marker", { id: "moveArrow", viewBox: "0 0 8 8", refX: 7, refY: 4, markerWidth: 5, markerHeight: 5, orient: "auto-start-reverse" });
    arrow.append(svg("path", { d: "M 0 0 L 8 4 L 0 8 z", fill: "#bd8cff" }));
    defs.append(arrow);
    deckSvg.append(defs);

    deckSvg.append(svg("polygon", {
      points: pointsString(screenPoints(data.deck.polygon)), fill: "#102a33", stroke: "#69939e", "stroke-width": .65,
    }));
    deckSvg.append(svg("polygon", { points: pointsString(screenPoints(data.deck.polygon)), fill: "url(#deckGrid)", stroke: "none" }));

    const zoneStyle = {
      bow_recovery: { fill: "#167d91", stroke: "#42d3ec", label: "回收布列 / 原位保障区" },
      stern_transition: { fill: "#725b20", stroke: "#f5b454", label: "舰艉过渡区" },
      starboard_transition: { fill: "#285f4e", stroke: "#51d3a2", label: "右舷待放飞区" },
    };
    Object.entries(data.deck.zones).forEach(([name, points]) => {
      const dynamicColor = colorFor(name, 55, 55);
      const style = zoneStyle[name] || { fill: dynamicColor, stroke: dynamicColor, label: name };
      deckSvg.append(svg("polygon", { points: pointsString(screenPoints(points)), fill: style.fill, "fill-opacity": .12, stroke: style.stroke, "stroke-opacity": .55, "stroke-width": .4, "stroke-dasharray": "2 1.4" }));
      const center = points.reduce((acc, point) => [acc[0] + point[0] / points.length, acc[1] + point[1] / points.length], [0, 0]);
      deckSvg.append(svg("text", { x: center[0], y: screenY(center[1]), fill: style.stroke, "fill-opacity": .58, "font-size": 3, "text-anchor": "middle", "letter-spacing": .25 }, style.label));
    });

    Object.entries(data.deck.obstacles).forEach(([name, points]) => {
      deckSvg.append(svg("polygon", { points: pointsString(screenPoints(points)), fill: "#071116", stroke: "#ff6d73", "stroke-opacity": .6, "stroke-width": .5 }));
      const center = points.reduce((acc, point) => [acc[0] + point[0] / points.length, acc[1] + point[1] / points.length], [0, 0]);
      deckSvg.append(svg("text", { x: center[0], y: screenY(center[1]), fill: "#ff9ba0", "font-size": 2.7, "text-anchor": "middle" }, name === "island" ? "舰岛 / 禁入" : name));
    });

    Object.entries(data.deck.sites).forEach(([id, site]) => {
      const siteY = screenY(site.pose[1]);
      const generated = site.source === "sampled";
      deckSvg.append(svg("circle", { cx: site.pose[0], cy: siteY, r: generated ? .26 : .65, fill: "#d7f3f7", "fill-opacity": generated ? .11 : .22 }));
      if (["B01", "B05", "T03", "T08"].includes(id)) {
        deckSvg.append(svg("text", { x: site.pose[0], y: siteY - 1.3, fill: "#87a5ae", "font-size": 2.2, "text-anchor": "middle" }, id));
      }
    });

    const recovery = data.deck.idealRecoveryPose;
    const recoveryY = screenY(recovery[1]);
    const star = svg("g", { transform: `translate(${recovery[0]} ${recoveryY})`, filter: "url(#softGlow)" });
    star.append(svg("path", { d: "M 0 -2.5 L .65 -.7 L 2.5 0 L .65 .7 L 0 2.5 L -.65 .7 L -2.5 0 L -.65 -.7 Z", fill: "#42d3ec", stroke: "#e8fbff", "stroke-width": .25 }));
    deckSvg.append(star);
    deckSvg.append(svg("text", { x: recovery[0] + 3.2, y: recoveryY + 1, fill: "#a8edf6", "font-size": 2.7 }, "理想回收点"));

    Object.entries(data.deck.runways).forEach(([id, runway]) => {
      const [exitX, exitY] = runway.pose;
      const [entryX, entryY] = runway.entryPose || runway.pose;
      if (runway.areaPolygon?.length) {
        deckSvg.append(svg("polygon", {
          points: pointsString(screenPoints(runway.areaPolygon)), fill: "#327fc4", "fill-opacity": .12,
          stroke: "#55a7ff", "stroke-opacity": .48, "stroke-width": .42,
        }));
      }
      deckSvg.append(svg("line", {
        x1: entryX, y1: screenY(entryY), x2: exitX, y2: screenY(exitY),
        stroke: "#55a7ff", "stroke-opacity": .78, "stroke-width": .7,
        "stroke-dasharray": "3 1",
      }));
      const heading = Math.atan2(exitY - entryY, exitX - entryX) * 180 / Math.PI;
      const marker = svg("g", { transform: `translate(${exitX} ${screenY(exitY)}) rotate(${-heading})` });
      marker.append(svg("path", { d: "M -3 -2 L 0 0 L -3 2 Z", fill: "#55a7ff", stroke: "#d7eaff", "stroke-width": .22 }));
      deckSvg.append(marker);
      deckSvg.append(svg("text", { x: (entryX + exitX) / 2, y: screenY((entryY + exitY) / 2) - 2.2, fill: "#8fc8ff", "font-size": 2.5, "text-anchor": "middle" }, id));
    });

    const scaleGroup = svg("g", { transform: `translate(${minX + margin} ${maxY - margin})` });
    scaleGroup.append(svg("line", { x1: 0, y1: 0, x2: 50, y2: 0, stroke: "#b7d1d7", "stroke-width": .55 }));
    [0, 25, 50].forEach((value) => scaleGroup.append(svg("line", { x1: value, y1: -1, x2: value, y2: 1, stroke: "#b7d1d7", "stroke-width": .4 })));
    scaleGroup.append(svg("text", { x: 25, y: -1.7, fill: "#87a5ae", "font-size": 2.4, "text-anchor": "middle" }, "50 m"));
    deckSvg.append(scaleGroup);
  }

  function completedPathPoints(record, progress) {
    const path = pathFor(record);
    if (path.length < 2) return path;
    const result = [path[0]];
    const targetIndex = Math.max(1, Math.min(path.length - 1, Math.ceil(progress * (path.length - 1))));
    for (let index = 1; index <= targetIndex; index += 1) result.push(path[index]);
    return result;
  }

  function renderDeck() {
    addDeckBase();
    const trails = svg("g", { class: "movement-trails" });
    const aircraftLayer = svg("g", { class: "aircraft-layer" });
    const showHistory = trailToggle.checked;

    movementRecords.forEach((record) => {
      if (currentTime < record.start_min) return;
      const path = pathFor(record);
      if (path.length < 2) return;
      const active = currentTime >= record.start_min && currentTime < record.end_min;
      if (!active && !showHistory) return;
      const color = operationStyle(record.operation).color;
      const polyline = svg("polyline", {
        points: pointsString(screenPoints(path)), fill: "none", stroke: color,
        "stroke-width": active ? .85 : .42, "stroke-opacity": active ? .9 : .17,
        "stroke-dasharray": active ? "2.2 1.2" : "1.3 1.7",
        "marker-end": active && record.operation === "relocate" ? "url(#moveArrow)" : "",
      });
      trails.append(polyline);
      if (active) {
        const progress = (currentTime - record.start_min) / Math.max(.0001, record.end_min - record.start_min);
        trails.append(svg("polyline", { points: pointsString(screenPoints(completedPathPoints(record, progress))), fill: "none", stroke: color, "stroke-width": 1.05, "stroke-linecap": "round", filter: "url(#softGlow)" }));
      }
    });
    deckSvg.append(trails);

    data.aircraft.forEach((definition) => {
      const snapshot = aircraftStateAt(definition, currentTime);
      if (!snapshot.pose) return;
      const [x, y, heading = 0] = snapshot.pose;
      const aircraftY = screenY(y);
      const outline = data.aircraftTypes[definition.type]?.outline || [];
      const color = aircraftColor(definition.type);
      const selected = definition.id === selectedAircraft;
      const group = svg("g", { class: `aircraft ${snapshot.state}`, "data-aircraft": definition.id, tabindex: 0, role: "button", "aria-label": `${definition.id} ${definition.type}` });
      const shapeGroup = svg("g", { transform: `translate(${x} ${aircraftY}) rotate(${-heading})` });
      if (selected) shapeGroup.append(svg("circle", { cx: 0, cy: 0, r: 10.5, fill: "none", stroke: "#f5fbfc", "stroke-width": .55, "stroke-dasharray": "1.5 1.2", "stroke-opacity": .8 }));
      if (snapshot.activeTasks.length) shapeGroup.append(svg("circle", { cx: 0, cy: 0, r: 9.3, fill: "none", stroke: operationStyle(snapshot.activeTasks[0].operation).color, "stroke-width": .9, "stroke-opacity": .85 }));
      if (outline.length) {
        shapeGroup.append(svg("polygon", { points: pointsString(screenRelativePoints(outline)), fill: color, "fill-opacity": definition.fixed ? .34 : .7, stroke: selected ? "#ffffff" : color, "stroke-width": selected ? .75 : .4, "vector-effect": "non-scaling-stroke" }));
      } else {
        const typeDefinition = data.aircraftTypes[definition.type] || {};
        const length = Number(typeDefinition.lengthM || 14);
        const width = Number(typeDefinition.widthM || 8);
        shapeGroup.append(svg("rect", { x: -length / 2, y: -width / 2, width: length, height: width, fill: color, "fill-opacity": .7, stroke: color, "stroke-width": .5 }));
      }
      shapeGroup.append(svg("line", { x1: 0, y1: 0, x2: 7, y2: 0, stroke: "#f3feff", "stroke-width": .45, "stroke-opacity": .75 }));
      group.append(shapeGroup);
      group.append(svg("text", { x, y: aircraftY + 1.1, fill: "#041014", "font-size": 2.9, "font-weight": 750, "text-anchor": "middle", "pointer-events": "none" }, definition.id));
      const title = svg("title", {}, `${definition.id} · ${definition.type} · ${stateLabel(snapshot)}`);
      group.append(title);
      group.addEventListener("click", () => { selectedAircraft = definition.id; renderAll(); });
      group.addEventListener("keydown", (event) => { if (event.key === "Enter" || event.key === " ") { selectedAircraft = definition.id; renderAll(); } });
      aircraftLayer.append(group);
    });
    deckSvg.append(aircraftLayer);
  }

  function stateLabel(snapshot) {
    const labels = { off_deck: "未上舰", parked: "停放", recovering: "回收滑行", supporting: "原位保障", relocating: "调运", launching: "放飞滑行", launched: "已放飞" };
    if (snapshot.activeTasks.length) return snapshot.activeTasks.map((record) => operationStyle(record.operation).label).join(" + ");
    return labels[snapshot.state] || snapshot.state;
  }

  function renderInspector() {
    const snapshots = data.aircraft.map((definition) => [definition, aircraftStateAt(definition, currentTime)]);
    const onDeck = snapshots.filter(([, snapshot]) => snapshot.pose).length;
    const supporting = snapshots.filter(([, snapshot]) => snapshot.activeTasks.length).length;
    const moving = snapshots.filter(([, snapshot]) => snapshot.activeMovement).length;
    const launched = snapshots.filter(([, snapshot]) => snapshot.state === "launched").length;
    $("#sliceSummary").innerHTML = `
      <div class="slice-metric"><span>甲板飞机</span><b>${onDeck}</b></div>
      <div class="slice-metric"><span>并行保障</span><b>${supporting}</b></div>
      <div class="slice-metric"><span>运动中</span><b>${moving}</b></div>
      <div class="slice-metric"><span>已放飞</span><b>${launched}</b></div>`;

    const definition = aircraftById[selectedAircraft];
    const detail = $("#aircraftDetail");
    if (!definition) {
      detail.className = "aircraft-detail empty-state";
      detail.textContent = "尚未选择飞机";
    } else {
      const snapshot = aircraftStateAt(definition, currentTime);
      const poseText = snapshot.pose ? `${fmt(snapshot.pose[0])}, ${fmt(snapshot.pose[1])} m` : "—";
      const activeText = snapshot.activeMovement ? operationStyle(snapshot.activeMovement.operation).label : snapshot.activeTasks.length ? snapshot.activeTasks.map((item) => operationStyle(item.operation).label).join(" + ") : "无";
      detail.className = "aircraft-detail";
      detail.innerHTML = `
        <div class="aircraft-title"><strong>${definition.id}</strong><span>${definition.type}</span></div>
        <div class="detail-grid">
          <div><small>当前状态</small><b>${stateLabel(snapshot)}</b></div>
          <div><small>当前机位</small><b>${snapshot.site || "动态位置"}</b></div>
          <div><small>坐标</small><b>${poseText}</b></div>
          <div><small>当前作业</small><b>${activeText}</b></div>
          <div><small>回收序位</small><b>${definition.recoveryOrder ?? "初始在舰"}</b></div>
          <div><small>放飞需求</small><b>${definition.launchRequired ? "需要放飞" : "不放飞"}</b></div>
        </div>`;
    }

    $("#relocationCount").textContent = `${relocationRecords.length} 段`;
    $("#relocationList").innerHTML = relocationRecords.map((record, index) => {
      const active = currentTime >= record.start_min && currentTime < record.end_min ? " active" : "";
      return `<button class="relocation-item${active}" data-relocation="${index}">
        <span class="plane">${record.aircraft_id}</span>
        <span><strong>${record.target} · ${fmt(record.end_min - record.start_min, 2)} min</strong><small>${fmt(record.origin?.[0] ?? 0)},${fmt(record.origin?.[1] ?? 0)} → ${fmt(record.destination?.[0] ?? 0)},${fmt(record.destination?.[1] ?? 0)}</small></span>
        <time>${formatMinutes(record.start_min, true)}</time>
      </button>`;
    }).join("") || '<div class="empty-state" style="min-height:70px">当前方案无调运记录</div>';
    document.querySelectorAll("[data-relocation]").forEach((button) => button.addEventListener("click", () => {
      const record = relocationRecords[Number(button.dataset.relocation)];
      selectedAircraft = record.aircraft_id;
      setTime((record.start_min + record.end_min) / 2, true);
    }));
  }

  function assignTracks(items) {
    const trackEnds = [];
    return items.map((item) => {
      let track = trackEnds.findIndex((end) => end <= item.start_min + 1e-6);
      if (track < 0) { track = trackEnds.length; trackEnds.push(0); }
      trackEnds[track] = item.end_min;
      return { item, track };
    });
  }

  function renderGantt() {
    const width = 1220;
    const labelWidth = 92;
    const rightPad = 25;
    const top = 31;
    const laneHeight = 43;
    const bottom = 23;
    const height = top + laneHeight * data.aircraft.length + bottom;
    const plotWidth = width - labelWidth - rightPad;
    const x = (time) => labelWidth + (time / Math.max(1, makespan)) * plotWidth;
    ganttSvg.innerHTML = "";
    ganttSvg.setAttribute("viewBox", `0 0 ${width} ${height}`);
    ganttSvg.setAttribute("height", height);

    const tickStep = makespan > 80 ? 10 : 5;
    for (let tick = 0; tick <= makespan + .001; tick += tickStep) {
      const tickX = x(tick);
      ganttSvg.append(svg("line", { x1: tickX, y1: top - 7, x2: tickX, y2: height - bottom, stroke: "#6e98a4", "stroke-opacity": .16, "stroke-width": 1 }));
      ganttSvg.append(svg("text", { x: tickX, y: 17, fill: "#87a5ae", "font-size": 9, "text-anchor": "middle" }, `${tick} min`));
    }

    data.aircraft.forEach((definition, index) => {
      const y = top + index * laneHeight;
      ganttSvg.append(svg("rect", { x: 0, y, width, height: laneHeight, fill: index % 2 ? "#0b1b22" : "#0d2027" }));
      ganttSvg.append(svg("line", { x1: 0, y1: y + laneHeight, x2: width, y2: y + laneHeight, stroke: "#23414c", "stroke-opacity": .55 }));
      ganttSvg.append(svg("text", { x: 14, y: y + 19, fill: definition.id === selectedAircraft ? "#ffffff" : "#d5e6e9", "font-size": 11, "font-weight": 700 }, definition.id));
      ganttSvg.append(svg("text", { x: 14, y: y + 32, fill: aircraftColor(definition.type), "font-size": 8 }, definition.type));
      const own = (recordsByAircraft[definition.id] || []).slice().sort((a, b) => a.start_min - b.start_min || a.end_min - b.end_min);
      const tracked = assignTracks(own);
      const maxTrack = Math.max(1, ...tracked.map((item) => item.track + 1));
      const barHeight = Math.min(13, (laneHeight - 9) / maxTrack);
      tracked.forEach(({ item, track }) => {
        const meta = operationStyle(item.operation);
        const barX = x(item.start_min);
        const barWidth = Math.max(2, x(item.end_min) - barX);
        const barY = y + 5 + track * barHeight;
        const rect = svg("rect", { x: barX, y: barY, width: barWidth, height: Math.max(6, barHeight - 1.5), fill: meta.color, "fill-opacity": currentTime >= item.start_min && currentTime < item.end_min ? .98 : .72, rx: 1.5, "data-operation": item.operation });
        rect.addEventListener("click", () => { selectedAircraft = item.aircraft_id; setTime(item.start_min + .001, true); });
        rect.addEventListener("mousemove", (event) => showTooltip(event, `<b>${item.aircraft_id} · ${meta.label}</b><br>${formatMinutes(item.start_min, true)} — ${formatMinutes(item.end_min, true)}<br>持续 ${fmt(item.end_min - item.start_min, 2)} min`));
        rect.addEventListener("mouseleave", hideTooltip);
        ganttSvg.append(rect);
        if (barWidth > 25) ganttSvg.append(svg("text", { x: barX + 5, y: barY + Math.max(6, barHeight - 1.5) / 2 + 3, fill: "#061116", "font-size": 8, "font-weight": 750, "pointer-events": "none" }, meta.short));
      });
    });

    [recoveryComplete, firstLaunchTime].forEach((time, index) => {
      const markerX = x(time);
      ganttSvg.append(svg("line", { x1: markerX, y1: top - 6, x2: markerX, y2: height - bottom, stroke: index ? "#55a7ff" : "#42d3ec", "stroke-width": 1, "stroke-dasharray": "3 3", "stroke-opacity": .7 }));
    });
    const cursorX = x(currentTime);
    ganttSvg.append(svg("line", { x1: cursorX, y1: top - 10, x2: cursorX, y2: height - bottom, stroke: "#ffffff", "stroke-width": 1.35, "stroke-opacity": .9 }));
    ganttSvg.append(svg("path", { d: `M ${cursorX - 4} ${top - 10} L ${cursorX + 4} ${top - 10} L ${cursorX} ${top - 4} Z`, fill: "#ffffff" }));
  }

  function showTooltip(event, html) {
    tooltip.innerHTML = html;
    tooltip.hidden = false;
    tooltip.style.left = `${Math.min(window.innerWidth - 260, event.clientX + 12)}px`;
    tooltip.style.top = `${Math.min(window.innerHeight - 90, event.clientY + 12)}px`;
  }
  function hideTooltip() { tooltip.hidden = true; }

  function updateHeader() {
    const phase = phaseAt(currentTime);
    $("#phaseName").textContent = phase.name;
    $("#phaseName").style.color = phase.color;
    $("#phaseCode").textContent = phase.code;
    $("#phaseCode").style.color = phase.color;
    $("#phaseCode").style.borderColor = phase.color;
    $("#currentTime").textContent = formatMinutes(currentTime);
    timeSlider.value = currentTime;
    playButton.textContent = playing ? "❚❚" : "▶";
  }

  function renderAll() {
    updateHeader();
    renderDeck();
    renderInspector();
    renderGantt();
  }

  function setTime(value, stopPlayback = false) {
    currentTime = Math.max(0, Math.min(makespan, Number(value)));
    if (stopPlayback) { playing = false; lastFrame = null; }
    renderAll();
  }

  function animate(timestamp) {
    if (!playing) return;
    if (lastFrame === null) lastFrame = timestamp;
    const deltaSeconds = (timestamp - lastFrame) / 1000;
    lastFrame = timestamp;
    const speed = Number($("#speedSelect").value);
    currentTime += deltaSeconds * .85 * speed;
    if (currentTime >= makespan) { currentTime = makespan; playing = false; lastFrame = null; }
    renderAll();
    if (playing) requestAnimationFrame(animate);
  }

  function setup() {
    $("#scenarioName").textContent = `${data.scenario} · 13.4414 px/m`;
    $("#scenarioStatus").textContent = data.schedule.status === "complete" ? "方案可行" : data.schedule.status;
    $("#kpiMakespan").textContent = `${fmt(makespan, 2)} min`;
    $("#kpiRecovery").textContent = `${fmt(recoveryComplete, 2)} min`;
    const recoveredCount = data.aircraft.filter((item) => item.recoveryOrder !== null).length;
    $("#kpiRecoveryDetail").textContent = `${recoveredCount} 架回收机完成布列`;
    $("#kpiSupport").textContent = `${fmt(Math.max(0, lastSupportEnd - recoveryComplete), 2)} min`;
    const launchCount = records.filter((record) => record.operation === "launch_taxi_and_takeoff").length;
    $("#kpiMoves").textContent = `${relocationRecords.length} / ${launchCount}`;
    $("#kpiLaunchDetail").textContent = "调运段 / 放飞架次";
    if (solver) {
      const panel = $("#solverPanel");
      const metrics = solver.metrics || solver;
      const solverName = solver.name || metrics.name || "solver";
      const solverLabel = solver.label || solverName;
      const ruleMakespan = Number(
        metrics.baseline_makespan_min
        ?? metrics.rule_makespan_min
        ?? metrics.incumbent_makespan_min,
      );
      const selectedMakespan = Number(metrics.selected_makespan_min ?? metrics.search_makespan_min ?? makespan);
      const gain = Number.isFinite(ruleMakespan) ? ruleMakespan - selectedMakespan : 0;
      const gainPct = ruleMakespan > 0 ? gain / ruleMakespan * 100 : 0;
      const acceptedIterations = (metrics.iterations || []).filter((item) => item.accepted).length;
      panel.hidden = false;
      $("#solverTitle").textContent = `${solverLabel} 求解详情`;
      $("#solverSource").textContent = metrics.selected_source || solverName;
      $("#solverRuleMakespan").textContent = Number.isFinite(ruleMakespan) ? `${fmt(ruleMakespan, 2)} min` : "—";
      $("#solverSelectedMakespan").textContent = `${fmt(selectedMakespan, 2)} min`;
      $("#solverImprovement").textContent = Number.isFinite(ruleMakespan)
        ? gain > 1e-6 ? `缩短 ${fmt(gain, 2)} min · ${fmt(gainPct, 2)}%` : Math.abs(gain) <= 1e-6 ? "与参考方案持平" : `增加 ${fmt(Math.abs(gain), 2)} min`
        : "该算法未提供基准解对比";
      if (metrics.repairs_attempted !== undefined) {
        $("#solverReferenceLabel").textContent = "规则保底方案";
        $("#solverReferenceDetail").textContent = "全局 incumbent";
        $("#solverSelectedLabel").textContent = "LNS 输出";
        $("#solverWorkLabel").textContent = "邻域修复";
        $("#solverRepairStats").textContent = `${metrics.successful_repairs || 0} / ${metrics.repairs_attempted || 0}`;
        $("#solverIterationStats").textContent = `${metrics.neighborhoods_generated || 0} 个邻域 · ${acceptedIterations} 轮接受`;
      } else if (metrics.expanded_transitions !== undefined) {
        $("#solverReferenceLabel").textContent = "规则 incumbent";
        $("#solverReferenceDetail").textContent = "搜索开始前的保底方案";
        $("#solverSelectedLabel").textContent = "Beam 输出";
        $("#solverWorkLabel").textContent = "搜索扩展";
        $("#solverRepairStats").textContent = `${metrics.expanded_transitions || 0} / ${metrics.expansion_budget ?? "—"}`;
        $("#solverIterationStats").textContent = `${metrics.unique_states || 0} 个状态 · ${metrics.completion_transitions || 0} 次补全转移`;
      } else {
        $("#solverReferenceLabel").textContent = "参考 / 保底方案";
        $("#solverReferenceDetail").textContent = "该算法未内置保底解";
        $("#solverSelectedLabel").textContent = "当前方案";
        $("#solverWorkLabel").textContent = "执行步数";
        $("#solverRepairStats").textContent = `${metrics.step_count ?? "—"} / ${metrics.step_limit ?? "—"}`;
        $("#solverIterationStats").textContent = "环境决策步 / 上限";
      }
      const guarantee = $("#solverGuarantee");
      const guaranteeValue = metrics.guarantee_satisfied
        ?? metrics.success_and_makespan_not_worse_than_rule
        ?? metrics.success_and_makespan_not_worse_than_incumbent;
      guarantee.classList.remove("failed", "warning", "neutral");
      if (data.schedule.termination_kind === "recovery_preflight_passed") {
        guarantee.classList.add("neutral");
        guarantee.querySelector(".guarantee-mark").textContent = "\u2713";
        guarantee.querySelector("b").textContent = "\u56de\u6536\u95e8\u7981\u901a\u8fc7\uff08\u975e\u5b8c\u6574\u4efb\u52a1\uff09";
        guarantee.querySelector("small").textContent = "\u8be5\u89c1\u8bc1\u4ec5\u9a8c\u8bc1\u56de\u6536\u9636\u6bb5\u7684\u7269\u7406\u53ef\u884c\u6027\uff0c\u672a\u4ee3\u8868\u4fdd\u969c\u4e0e\u653e\u98de\u5168\u6d41\u7a0b\u5b8c\u6210\u3002";
      } else if (guaranteeValue === undefined) {
        const complete = data.schedule.status === "complete";
        guarantee.classList.add(complete ? "neutral" : "failed");
        guarantee.querySelector(".guarantee-mark").textContent = complete ? "•" : "!";
        guarantee.querySelector("b").textContent = complete ? "方案执行完成" : "方案未完成";
        guarantee.querySelector("small").textContent = "该算法未声明相对基线保底断言";
      } else {
        const safe = Boolean(guaranteeValue);
        guarantee.classList.toggle("failed", !safe);
        guarantee.querySelector(".guarantee-mark").textContent = safe ? "✓" : "!";
        guarantee.querySelector("b").textContent = safe ? "保底断言通过" : "保底断言未通过";
        guarantee.querySelector("small").textContent = "成功性与完工时间不劣于内部参考方案";
      }
    }
    timeSlider.max = makespan;
    timeSlider.step = .01;

    $("#ganttLegend").innerHTML = [...operationNames].map((operation) => {
      const meta = operationStyle(operation);
      return `<span><i style="background:${meta.color}"></i>${meta.label}</span>`;
    }).join("");
    playButton.addEventListener("click", () => {
      if (currentTime >= makespan) currentTime = 0;
      playing = !playing;
      lastFrame = null;
      updateHeader();
      if (playing) requestAnimationFrame(animate);
    });
    timeSlider.addEventListener("input", () => setTime(timeSlider.value, true));
    trailToggle.addEventListener("change", renderDeck);
    document.querySelectorAll("[data-view]").forEach((button) => button.addEventListener("click", () => {
      document.querySelectorAll("[data-view]").forEach((item) => item.classList.toggle("active", item === button));
      viewMode = button.dataset.view;
      if (viewMode === "recovery") setTime(recoveryComplete, true);
      else if (viewMode === "launch") setTime(Math.max(0, firstLaunchTime - .001), true);
      else setTime(0, true);
    }));
    window.addEventListener("resize", () => renderGantt());
    renderBenchmarkPanel();
    renderAll();
  }

  setup();
})();
