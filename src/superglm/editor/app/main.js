import { canShowContributions, showsRelativity } from "./chart/display.js";
import { EditorAPIError, editorClient } from "./api/client.js";
import {
  CHECK_REPORTS, REPORT_NAMES, canonicalThreshold, graphKey, isAddedGraphKey, isCheckReport, isGraphEvidenceKey,
  isOnOpenKey, isReportName, isReportView, parseGraphKey
} from "./api/contracts.js";
import {
  bindPointLens,
  bindPointTooltip,
  drawChart,
  groupedTerms,
  selectionSpanRange,
  updateChartSelection
} from "./chart.js";
import { copyText } from "./views/clipboard.js";
import {
  declaredOf, foundOrPinned, reaches, ruleChange, ruleIconState, withNumbers, withReach, withoutPick
} from "./rule_actions.js";
import { pickOf, withSubject } from "./state/subject.js";
import { bindDragWatch } from "./chart/anchor_marks.js";
import { chartSize } from "./chart/geometry.js";
import { drawKnotBasis } from "./chart/basis_overlay.js";
import { NO_KNOT_GESTURE, drawKnotLayer } from "./chart/knot_marks.js";
import { drawRuleLayers } from "./chart/rule_marks.js";
import { bindKnotGestures } from "./knot_gestures.js";
import { ZOOMING_GRAPHS } from "./chart/check_plots.js";
import { CHANGE_RUNNING, knotToolState } from "./knots.js";
import { bindHistory, renderHistory } from "./history.js";
import { renderMetricGrid } from "./metrics.js";
import { renderReport } from "./reports.js";
import { shapeButtonState, shapeRangeForSelection } from "./shapes.js";
import { createEditorActions } from "./state/actions.js";
import { CHECK_UNANSWERED, assessEntry, assessGroups, guideView, openableView, overviewReports, tabOf } from "./state/assess.js";
import {
  canAddGraph, graphViewGone, holdsGraph, loadGraphChoice, saveGraphChoice, withGraphChoice, withPicker
} from "./state/graph_choice.js";
import {
  drawnKey,
  evidenceAt,
  selectActiveTermName,
  selectCheckInputs,
  selectSplitColumns,
  selectCurrentSelection,
  selectCurrentTerm,
  selectEvidenceNeedsRefresh,
  selectGroupDisplayMode,
  selectModelRevision,
  selectOfferedChecks,
  selectOfferedGraphs,
  selectPendingSteps,
  selectStructuralOff,
  selectThresholdShare,
  selectRenderableTerm,
  selectShownCompare,
  selectShownGraphs,
  selectSnapshot,
  selectSummaryLevelDisplay,
  selectVisibleEvidencePanels,
  selectWaitingTerms
} from "./state/selectors.js";
import {
  JOB_REPORTS,
  createEditorStore,
  createInitialEditorState,
  patchView as patchViewState,
  setPreviewTerm as setPreviewTermState
} from "./state/store.js";
import {
  clientTransitionTiming,
  createEvidenceTimingTracker
} from "./state/timing.js";
import {
  applySummaryView,
  refitPendingTransition,
  renderSummary,
  runDistributionProfile,
  showDistributionProfileDialog,
  runOffsetRefit,
  revertTransition,
  stageBasis,
  stageCollapse,
  stageKnots,
  stageOnCurve,
  stageReference,
  stageRules,
  stageShapeRange,
  stageSpecial,
  stageUngroup
} from "./summary.js";
import { freeLevelsShown, specialActions } from "./specials.js";
import { unsmoothedEntry, unsmoothedToggle, withUnsmoothed } from "./unsmoothed.js";
import { CLICK_SLOP, bindInteractions } from "./interactions.js";
import { previewEta } from "./distribution/preview.js";
import {
  withRiskAdded, withRiskRemoved, withRiskSelected, withRiskValue, withRiskValues
} from "./state/risk.js";
import { createRiskController } from "./views/risk_controller.js";
import { defaultRiskLine, renderRiskPanel, riskPlotsHost } from "./views/risk_panel.js";
import { bindAppBar, renderAppBar, revertAvailable } from "./views/app_bar.js";
import { bindAssessList } from "./views/assess_list.js";
import { bindChartFocus } from "./views/chart_focus.js";
import { bindCheckDrawing, plotted } from "./views/check_drawing.js";
import { moveViewport, splitOf, viewportDomain } from "./chart/check_zoom.js";
import { bindOverview, drawOverview, overviewGroups } from "./views/assess_overview.js";
import {
  checkPayload,
  compareSwitch,
  differsFromFit,
  flaggedChecks,
  kindOf,
  asksOnOpen,
  onOpenStatus,
  renderCheckHeading,
  renderCompareSwitch,
  renderHighlightSwitch,
  sceneKindOf
} from "./views/assess_check.js";
import {
  bindGraphInputs, bindGraphPicker, focusGraphPicker, pickerModel, renderGraphInputs, renderGraphPicker, retargetedInputs
} from "./views/graph_picker.js";
import {
  placeTermViewToggle,
  renderContextBar,
  renderNewLevelsControl,
  renderRuleChip
} from "./views/context_bar.js";
import { createCVTab } from "./views/cv_tab.js";
import { createDiagnoseTab } from "./views/diagnose_tab.js";
import { bindExportDialog } from "./views/export_dialog.js";
import {
  bindFeatureList,
  readFeatureListOpen,
  renderFeatureList,
  storeFeatureListOpen
} from "./views/feature_list.js";
import { hasParameters, parameterGroups, pieceGroups, withInteractions } from "./views/feature_groups.js";
import { bandText, drawInteractionChart } from "./chart/interaction_chart.js";
import { showFeature, zoomKey } from "./state/feature_view.js";
import { thresholdCard, thresholdCardMarkup } from "./views/threshold_card.js";
import { offeredKnotTool as sessionKnotTool, renderStructuralOff } from "./views/refit_tools.js";
import { fillHelpDrawer, renderHelpDrawer } from "./views/help_drawer.js";
import { guideDirection, guideParameter, hasGuide } from "./views/guide_content.js";
import {
  bindMeanControls, checkNotesMarkup, meanControls, renderCheckNotes, renderMeanControls, restoreMeanControls
} from "./views/mean_view.js";
import { syncCompareView, withCompareView } from "./state/compare_view.js";
import { bindReadingGuide } from "./views/reading_guide.js";
import {
  bindKnotBar,
  renderKnotBar,
  renderKnotChip,
  renderKnotStatus
} from "./views/knot_bar.js";
import { bindInspector, renderInspector } from "./views/inspector.js";
import {
  bindJoinToggle,
  effectiveShapeJoin,
  readShapeJoin,
  renderJoinToggle,
  storeShapeJoin
} from "./views/join_toggle.js";
import { jobPillState, pillJob, refitPillState, renderJobPill } from "./views/job_pill.js";
import { bindPopovers } from "./views/popover.js";
import {
  bindSettingsPane,
  loadSettings,
  onSettingsChange,
  renderSettingsPane,
  saveSettings
} from "./views/settings.js";
import {
  bindSummaryFilter,
  bindSummarySearch,
  bindSummarySections,
  isSpliceSummary,
  renderSummaryFilter,
  spliceSummaryMarkup,
  waitingCounts
} from "./views/summary_view.js";
import { mountThemeSwitch } from "./views/theme.js";
import {
  DISTRIBUTION_FAILED,
  DISTRIBUTION_LOADING,
  DISTRIBUTION_SUPERSEDED,
  DISTRIBUTION_UNDRAWABLE,
  defaultLineState,
  distributionFailure,
  renderDistributionMessage,
  renderDistributionPanel
} from "./views/distribution_panel.js";
import {
  RATING_TABLE_FAILED,
  RATING_TABLE_LOADING,
  bindTermViewToggle,
  ratingTableMessage,
  ratingTableModel,
  renderRatingTable,
  renderTermViewToggle
} from "./views/rating_table.js";
import { bindToolRail, renderToolRail } from "./views/tool_rail.js";
import {
  assessWindowUrl,
  coalesce,
  createSessionPeer,
  followGraphChoice,
  readAssessWindow,
  sessionKey,
  syncChannelName
} from "./views/window_sync.js";

// Inside a notebook cell the page reaches Python over widget messages.
const notebookHost = globalThis.superglmEditorHost?.kind === "notebook";
// A second window, opened from Assess, shows Assess alone on the view its address
// names, and only watches: it edits nothing and starts no job. index.html's head
// script marks it before the first paint; a notebook cell strips that script.
const assessWindowView = notebookHost ? null : readAssessWindow(window.location.search);
const assessWindow = assessWindowView !== null;
// Whether this window may change the graphs Assess shows: "+", the list's Add a graph row, the
// large view's Remove and input selects and a card's × all read it. The second window follows the main one's.
const canChangeGraphs = !assessWindow;
if (assessWindow) {
  document.documentElement.dataset.window = "assess";
  document.title = "Assess · SuperGLM Editor";
  // Hidden, not only by style, so the tabs' arrow keys pass over it.
  document.getElementById("editorTab").hidden = true;
}

const appBar = document.getElementById("appBar");
const undoAction = document.getElementById("undoAction");
const redoAction = document.getElementById("redoAction");
const revertAction = document.getElementById("revertAction");
const refreshAction = document.getElementById("refreshAction");
const refitPendingAction = document.getElementById("refitPendingAction");
const refitPendingCount = document.getElementById("refitPendingCount");
const refitPill = document.getElementById("refitPill");
const appShell = document.querySelector(".app-shell");
const appBusyOverlay = document.getElementById("appBusyOverlay");
const appBusyAnnouncement = document.getElementById("appBusyAnnouncement");
const appBusyTitle = document.getElementById("appBusyTitle");
const appBusyMessage = document.getElementById("appBusyMessage");
const appBusyDetail = document.getElementById("appBusyDetail");
const appAlert = document.getElementById("appAlert");
const appAlertMessage = document.getElementById("appAlertMessage");
const appAlertRetry = document.getElementById("appAlertRetry");
const appAlertDismiss = document.getElementById("appAlertDismiss");
const contextBar = document.querySelector(".context-bar");
const editorView = document.getElementById("editorView");
const assessView = document.getElementById("assessView");
const assessRows = document.getElementById("assessRows");
const assessOverview = document.getElementById("assessOverview");
const assessCards = document.getElementById("assessCards");
const graphPicker = document.getElementById("graphPicker");
const overviewCompare = document.getElementById("overviewCompare");
const overviewHighlight = document.getElementById("overviewHighlight");
const checkPanel = document.getElementById("checkPanel");
const checkFreshness = document.getElementById("checkFreshness");
const checkRetry = document.getElementById("checkRetry");
const checkUpdate = document.getElementById("checkUpdate");
const checkProgress = document.getElementById("checkProgress");
const checkCompare = document.getElementById("checkCompare");
const checkHighlight = document.getElementById("checkHighlight");
const checkFrame = document.getElementById("checkFrame");
const checkHome = document.getElementById("checkHome");
const checkInputs = document.getElementById("checkInputs");
const checkMeanControls = document.getElementById("checkMeanControls");
const checkNotes = document.getElementById("checkNotes");
const checkRemove = document.getElementById("checkRemove");
const checkNodes = Object.freeze({
  title: document.getElementById("checkTitle"),
  help: document.getElementById("checkHelp"),
  split: document.getElementById("checkSplit"),
  legend: document.getElementById("checkLegend"),
  frame: checkFrame,
  band: document.getElementById("checkBandKey"),
  live: document.getElementById("checkReadoutLive")
});
// The open graph's reading guide: its kind, the model's second parameter, the edited model's
// answer, and the revision that answer was made at, which seeds its lineup; nothing while no
// graph is drawn large, or while what it draws has no guide. Edit against fit in By threshold
// mode reads its facet's guide and answer. An ask moves the evidence's revision before its
// answer lands, so the answer's revision is its payload's own.
function guideModel() {
  const state = store.getState();
  const view = state.view.activeView;
  if (!isGraphView(view) || checkPanel.hidden) return null;
  const shown = drawnKey(state, view);
  const kind = sceneKindOf(shown);
  if (!hasGuide(kind)) return null;
  const evidence = evidenceAt(state, shown);
  const payload = checkPayload(evidence);
  const answered = payload?.report === kind && payload.available && payload.models.edited.available;
  return {
    kind,
    param: guideParameter(state.remote.snapshot),
    direction: guideDirection(state.remote.snapshot),
    body: answered ? payload.models.edited : null,
    revision: payload?.model_revision ?? evidence.revision ?? 0
  };
}
// The reading guide opens only from its button or a check's Help link (views/reading_guide.js).
const readingGuide = bindReadingGuide(
  { button: document.getElementById("checkGuide"), panel: document.getElementById("checkGuidePanel") },
  { read: guideModel }
);
const reportPanel = document.getElementById("reportPanel");
const reportTitle = document.getElementById("reportTitle");
const reportStatus = document.getElementById("reportStatus");
const reportFreshness = document.getElementById("reportFreshness");
const reportRetry = document.getElementById("reportRetry");
const reportFrame = document.getElementById("reportFrame");
const svg = document.getElementById("chart");
const selectionMenu = document.getElementById("selectionMenu");
const plotColumn = document.querySelector(".plot-column");
const termViewToggle = document.getElementById("termViewToggle");
const ratingTableFrame = document.getElementById("ratingTableFrame");
const distributionPanel = document.getElementById("distributionPanel");
const riskView = document.getElementById("riskView");
const riskPanel = document.getElementById("riskPanel");
const explainTab = document.getElementById("explainTab");
const featureListNodes = Object.freeze({
  root: document.getElementById("featureList"),
  search: document.getElementById("featureSearch"),
  rows: document.getElementById("featureRows"),
  toggle: document.getElementById("featureListToggle"),
  strip: document.getElementById("featureListStrip")
});
let featureQuery = "";
// A splice's threshold card heads the feature list; any other session has none.
const thresholdCardNode = document.createElement("section");
thresholdCardNode.className = "threshold-card";
thresholdCardNode.setAttribute("aria-label", "Threshold");
thresholdCardNode.hidden = true;
featureListNodes.rows?.before(thresholdCardNode);
// Open by default only where the open list still leaves the chart 600px beside
// the inspector: 1086px plus the 192px the open list takes over its strip.
let featureListOpen = readFeatureListOpen(window.matchMedia("(min-width: 1278px)").matches);
const termNameNode = document.getElementById("termName");
const termKind = document.getElementById("termKind");
const termEdf = document.getElementById("termEdf");
const termReference = document.getElementById("termReference");
const termRule = document.getElementById("termRule");
const termKnots = document.getElementById("termKnots");
const knotBarNodes = Object.freeze({
  root: document.getElementById("knotBar"),
  fewer: document.getElementById("knotFewer"),
  count: document.getElementById("knotCount"),
  more: document.getElementById("knotMore"),
  rule: document.getElementById("knotRule"),
  hand: document.getElementById("knotRuleHand"),
  alphaWrap: document.getElementById("knotAlphaWrap"),
  alpha: document.getElementById("knotAlpha"),
  reset: document.getElementById("knotReset"),
  kind: document.getElementById("knotKind"),
  shrink: document.getElementById("knotShrink")
});
// Knots mode's gesture in progress; bound once the chart's other gestures are.
let knotGestures = null;
const helpAction = document.getElementById("helpAction");
const inspectorToggle = document.getElementById("inspectorToggle");
const inspectorNode = document.getElementById("inspector");
const inspectorClose = document.getElementById("inspectorClose");
const inspectorScrim = document.getElementById("inspectorScrim");
const helpPane = document.getElementById("helpPane");
const toolRail = document.getElementById("toolRail");
const groupDisplayWrap = document.getElementById("groupDisplayWrap");
const groupDisplayMode = document.getElementById("groupDisplayMode");
const newLevelsWrap = document.getElementById("newLevelsWrap");
const newLevelsMode = document.getElementById("newLevelsMode");
const handleCountWrap = document.getElementById("handleCountWrap");
const handleCount = document.getElementById("handleCount");
const handleCountValue = document.getElementById("handleCountValue");
const basisToggle = document.getElementById("basisToggle");
const contribPlay = document.getElementById("contribPlay");
const contribTools = document.getElementById("contribTools");
const resetZoom = document.getElementById("resetZoom");
const ciToggle = document.getElementById("ciToggle");
const resetOrder = document.getElementById("resetOrder");
const exportAction = document.getElementById("exportAction");
const exportDialog = document.getElementById("exportDialog");
const exportDialogClose = document.getElementById("exportDialogClose");
const exportDirectory = document.getElementById("exportDirectory");
const exportOpenDirectory = document.getElementById("exportOpenDirectory");
const exportCopy = document.getElementById("exportCopy");
const exportFilename = document.getElementById("exportFilename");
const exportSave = document.getElementById("exportSave");
const exportDownload = document.getElementById("exportDownload");
const exportStatus = document.getElementById("exportStatus");
const exportFormatInputs = [...document.querySelectorAll('input[name="exportFormat"]')];
const exportPendingNote = document.getElementById("exportPendingNote");
const collapseLevels = document.getElementById("collapseLevels");
const ungroupLevels = document.getElementById("ungroupLevels");
const setReference = document.getElementById("setReference");
const makeSpecial = document.getElementById("makeSpecial");
const returnToCurve = document.getElementById("returnToCurve");
const freeLevelsToggle = document.getElementById("freeLevelsToggle");
const unsmoothedButton = document.getElementById("unsmoothedToggle");
const shapeButtons = [...document.querySelectorAll("button[data-shape-degree]")];
const ruleButtons = [...document.querySelectorAll("button[data-rule]")];
const ruleRow = document.getElementById("ruleRow");
const pickButtons = Object.fromEntries([...document.querySelectorAll("button[data-pick]")].map((b) => [b.dataset.pick, b]));
const ruleNumbers = [...document.querySelectorAll("label[data-number]")];
const rulePython = document.getElementById("rulePython");
const shapeJoin = document.getElementById("shapeJoin");
const shapeJoinSeparator = document.getElementById("shapeJoinSeparator");
const selectionRefitBreak = document.getElementById("selectionRefitBreak");
const selectionRefitLabel = document.getElementById("selectionRefitLabel");
const metricSelect = document.getElementById("metricSelect");
const metricGrid = document.getElementById("metricGrid");
const metricFreshness = document.getElementById("metricFreshness");
const metricRetry = document.getElementById("metricRetry");
const summarySource = document.getElementById("summarySource");
const summaryLevelDisplayInputs = /** @type {HTMLInputElement[]} */ (
  [...document.querySelectorAll('input[name="summaryLevelDisplay"]')]
);
const refitOffset = document.getElementById("refitOffset");
const reprofileTweedie = document.getElementById("reprofileTweedie");
const reprofileNb2 = document.getElementById("reprofileNb2");
const profileDialog = document.getElementById("profileDialog");
const profileDialogTitle = document.getElementById("profileDialogTitle");
const profileDialogDescription = document.getElementById("profileDialogDescription");
const profileDialogClose = document.getElementById("profileDialogClose");
const profileOptions = document.getElementById("profileOptions");
const profileTolerance = document.getElementById("profileTolerance");
const profileRun = document.getElementById("profileRun");
const profileProgress = document.getElementById("profileProgress");
const profileTraceStatus = document.getElementById("profileTraceStatus");
const profileTraceLegend = document.getElementById("profileTraceLegend");
const profileTracePlot = document.getElementById("profileTracePlot");
const profileTraceTable = document.getElementById("profileTraceTable");
const summaryStatus = document.getElementById("summaryStatus");
const summaryPane = document.getElementById("summaryPane");
const summaryRetry = document.getElementById("summaryRetry");
const summaryNote = document.getElementById("summaryNote");
const summaryFrame = document.getElementById("summaryFrame");
const summarySearch = document.getElementById("summarySearch");
const summarySearchCount = document.getElementById("summarySearchCount");
const summaryFilterNode = document.getElementById("summaryFilter");
const summaryHeader = document.getElementById("summaryHeader");
const summaryModelChips = document.getElementById("summaryModelChips");
const summaryTiles = document.getElementById("summaryTiles");
let summaryQuery = "";
let summaryFilter = "all";
// Sections the analyst opened or closed; cleared when the chart's term or the
// search changes, so the summary goes back to following the chart.
const summaryToggled = new Map();
const settingsTiming = document.getElementById("settingsTiming");
const settingsNodes = Object.freeze({
  root: document.getElementById("settingsPane"),
  buildDuration: document.getElementById("buildDuration"),
  buildDurationValue: document.getElementById("buildDurationValue"),
  timing: settingsTiming
});
const historyFrame = document.getElementById("historyFrame");
const statusNode = document.getElementById("status");
const uiPopover = document.getElementById("uiPopover");
if (!uiPopover) throw new Error("Editor popover element is missing");
// The one owner of the popover: a renderer that writes over anchors tells it (`anchorUpdated`).
const popovers = bindPopovers({
  root: document, popover: uiPopover, splice: () => store.getState().remote.snapshot?.splice !== undefined
});

let buildProgress = null;
let buildFrame = null;
let renderedTerm = "";
let appBusyTimer = null;
let appBusyStarted = 0;
let appBusyActive = false;
let appBusyOpener = null;
let retryInProgress = false;
let retryRecovery = null;
let latestTransitionTiming = null;
let latestTimingNote = "";

const store = createEditorStore(createInitialEditorState());
// The graphs chosen in Assess are this browser's, kept beside the Settings; another window's
// change arrives through the storage event and is not written back (state/graph_choice.js,
// views/window_sync.js). Loading the stored choice here asks nothing; another window's
// retarget of the graph on screen asks what its view draws on open (state/actions.js).
store.update((state) => withGraphChoice(state, { type: "load", value: loadGraphChoice() }));
store.subscribe((state) => state.view.graphChoice, (choice) => saveGraphChoice(choice));
const actions = createEditorActions({
  store,
  client: editorClient,
  scheduleVisibleEvidence,
  onHeld: sayHeld
});
followGraphChoice(window, (value) => actions.takeGraphChoice(value));
const evidenceTiming = createEvidenceTimingTracker({
  onComplete: (panel) => {
    renderTimingReadout();
    // A view asked on open says how long its last read took.
    if (asksOnOpen(panel)) renderCheckPanel();
  }
});

// A re-read of the session asked for by another view of it: once for a burst.
// It resolves to whether the re-read succeeded.
const rereadSession = coalesce(async () => (await actions.refreshFromPythonWhenIdle()).ok);

// The windows of one editor tell each other when the session moved, and when a
// job started or ended (views/window_sync.js). A notebook cell has no second window.
const peer = notebookHost ? null : createSessionPeer({
  name: syncChannelName(window.location.href),
  Channel: globalThis.BroadcastChannel,
  key: () => sessionKey(store.getState().remote.snapshot),
  onJobNews: () => actions.lapseReports(JOB_REPORTS),
  reread: rereadSession
});

// The Cross-validation tab draws into the report frame, which the other
// reports share, so it draws a job's progress only while it is the open view.
// A finished Run CV or Final fit changes the tab, and a Final fit also what
// Export offers; a mutation running when it publishes may hold a snapshot from
// before it, so the refresh waits for that mutation to settle.
const cvTab = createCVTab({
  frame: reportFrame,
  client: editorClient,
  onJobSettled: async (kind, job) => {
    const settle = () => actions.settleJob(kind, JOB_REPORTS);
    // An end another window told of, and whose re-read succeeded, is not settled twice.
    await (peer ? peer.sawJob({ id: job.job_id, phase: "settled" }, settle) : settle());
    renderPill();
  },
  onJobChange: () => {
    for (const job of Object.values(cvTab.jobs())) {
      if (job?.status === "running") void peer?.sawJob({ id: job.job_id, phase: "started" });
    }
    renderPill();
  },
  onDiagnose: (fitId) => {
    diagnoseTab.select(fitId);
    void showView("diagnose");
  },
  isShown: () => store.getState().view.activeView === "cv",
  watchOnly: assessWindow
});
const diagnoseTab = createDiagnoseTab({
  frame: reportFrame,
  isShown: () => store.getState().view.activeView === "diagnose"
});

// The pill names a background job on every tab. One that has ended stays until
// its tab has been opened.
const jobPill = document.getElementById("jobPill");
let pillSeenJob = "";

function renderPill() {
  if (!jobPill) return;
  const job = pillJob(cvTab.jobs());
  const pill = jobPillState(job, job?.job_id === pillSeenJob);
  if (job && job.status !== "running" && pill?.view === store.getState().view.activeView) {
    pillSeenJob = job.job_id;
    renderJobPill(jobPill, null);
    return;
  }
  renderJobPill(jobPill, pill);
}

const undo = () => actions.executeStateMutation({
  name: "undo",
  path: "/op",
  payload: { operation: "undo" }
});
const redo = () => actions.executeStateMutation({
  name: "redo",
  path: "/op",
  payload: { operation: "redo" }
});

bindAppBar({
  root: appBar,
  undoButton: undoAction,
  redoButton: redoAction,
  revertButton: revertAction,
  refreshButton: refreshAction,
  refitButton: refitPendingAction,
  onView: showView,
  onUndo: undo,
  onRedo: redo,
  onRevert: () => runStructuralRefit(revertTransition()),
  onRefresh: refreshFromPython,
  onRefit: refitPending,
  shortcuts: !assessWindow
});
// The DAY / NIGHT switch keeps "Follow the browser" equal to the theme key.
mountThemeSwitch({
  button: document.getElementById("themeSwitch"),
  root: document.documentElement,
  media: window.matchMedia("(prefers-color-scheme: dark)"),
  settings: { load: loadSettings, save: saveSettings, subscribe: onSettingsChange }
});

// Settings keep their choices in this browser (views/settings.js).
function renderSettingsView() {
  renderSettingsPane(settingsNodes, { settings: loadSettings() });
  // The selection menu names its structural row by what its icons do.
  selectionRefitLabel.textContent = loadSettings().refitEveryChange ? "Refit" : "Structure";
}

bindSettingsPane(settingsNodes, {
  onToggle: (key) => saveSettings({ [key]: !loadSettings()[key] }),
  onGroupsDefault: (groupsDefault) => saveSettings({ groupsDefault }),
  onBuildDuration: (buildDurationMs) => saveSettings({ buildDurationMs })
});
onSettingsChange(renderSettingsView);
renderSettingsView();

async function refreshFromPython() {
  const result = await actions.refreshFromPython();
  if (result.ok) {
    statusNode.textContent = `Synced with Python · revision ${result.snapshot.model_revision}`;
  } else if (!result.skipped) {
    statusNode.textContent = result.error.message;
    statusNode.classList.add("is-error");
  }
}

const chartContext = {
  svg,
  selectionMenu,
  zoomState: () => store.getState().view.zoomByTerm,
  selectedTerm,
  visualMode,
  showCi: () => store.getState().view.showCi,
  freeLevels: () => shownFreeLevels(),
  unsmoothed: () => shownUnsmoothed(),
  showContrib: () => store.getState().view.showContrib,
  buildProgress: () => buildProgress,
  groupDisplayMode: () => activeGroupDisplayMode(),
  selectionAnchor: () => store.getState().view.selectionAnchor,
  selectionSpan: () => store.getState().view.selectionSpan,
  knotUi: () => (knotGestures ? knotGestures.ui() : NO_KNOT_GESTURE),
  subject: () => store.getState().view.subject
};

let openHelp = () => inspectorToggle.click();

// The inspector sits beside the chart only where a 600px chart, the tool rail,
// the collapsed feature strip and the inspector all fit.
const narrowQuery = window.matchMedia("(max-width: 1085px)");
// A check's Help link opens its reading guide on that check, or on the first graph of its kind
// shown; where none is shown, the choice of graphs opens instead, at the graph's inputs, or at
// its list, where a hidden default offers Add.
renderHelpDrawer(helpPane, {
  onGuide: (kind) => void openGuide(kind),
  splice: store.getState().remote.snapshot?.splice !== undefined
});
// A splice's Help speaks of rows where another session's speaks of exposure.
store.subscribe((state) => state.remote.snapshot?.splice !== undefined, (splice) => fillHelpDrawer(helpPane, splice));
async function openGuide(kind) {
  const state = store.getState();
  const view = state.view.activeView;
  const target = guideView(view, selectShownGraphs(state), kind);
  if (target === null) {
    moveView("assess");
    if (!graphAddable(store.getState()) || !selectOfferedGraphs(store.getState()).includes(kind)) return;
    store.update((next) => withPicker(next, { type: "open" }));
    store.update((next) => withPicker(next, { type: "pick", kind }));
    focusGraphPicker(graphPicker);
    return;
  }
  // A guide's sketches need no body: the view moves to its graph and asks nothing.
  if (target !== view) moveView(target);
  // The guide opened is the one the view draws: a mode's own where it has one.
  const model = guideModel();
  if (model) readingGuide.open(model.kind);
}
const inspector = bindInspector({
  root: inspectorNode,
  toggle: inspectorToggle,
  closeButton: inspectorClose,
  scrim: inspectorScrim,
  onPanelChange: (panel) => {
    actions.patchView({ inspectorPane: panel });
    const snapshot = store.getState().remote.snapshot;
    if (panel === "history" && snapshot) renderHistory(snapshot.timeline, historyFrame);
    scheduleVisibleEvidenceCatchUp();
  },
  onOpenChange: (open) => {
    actions.patchView({ inspectorOpen: open });
    if (open) scheduleVisibleEvidenceCatchUp();
  },
  isOpen: () => store.getState().view.inspectorOpen,
  isNarrow: () => narrowQuery.matches,
});
openHelp = () => inspector.open("help");

// A History note is saved through the action controller like an edit, so a
// failed save gets the same alert and Retry.
bindHistory(historyFrame, {
  onNote: (id, note) => executeStateMutation("/note", { id, note })
});

function renderInspectorView() {
  const view = store.getState().view;
  renderInspector({
    root: inspectorNode,
    toggle: inspectorToggle,
    scrim: inspectorScrim,
    panel: view.inspectorPane,
    open: view.inspectorOpen,
    narrow: narrowQuery.matches,
  });
}

/** @param {MediaQueryList|MediaQueryListEvent} [event] */
function syncViewport(event = narrowQuery) {
  const focusIsInsideClosingInspector =
    event.matches && inspectorNode.contains(document.activeElement);
  if (focusIsInsideClosingInspector) {
    inspector.close({ restoreFocus: false });
    inspectorToggle.focus();
  } else {
    const open = !event.matches;
    actions.patchView({ inspectorOpen: open });
    if (open) scheduleVisibleEvidenceCatchUp();
  }
  renderInspectorView();
}

store.subscribe(
  (state) => ({ pane: state.view.inspectorPane, open: state.view.inspectorOpen }),
  renderInspectorView,
  (left, right) => left.pane === right.pane && left.open === right.open,
);
narrowQuery.addEventListener("change", syncViewport);
syncViewport();

// The chart is drawn at its own pixel size, so a panel that changes size is
// redrawn inside the observer callback: that runs once per frame, after
// layout and before paint, so no frame shows the old drawing scaled. The
// redraw never changes the chart's layout, so it cannot loop. A hidden chart
// keeps its drawing until it is shown again.
new ResizeObserver(redrawChartToFit).observe(svg);

// The distribution panel is drawn at its own width, and its fan's colours are
// read from the theme, so a new width or theme redraws it.
let distributionWidth = 0;
new ResizeObserver(() => {
  if (distributionPanel.clientWidth === distributionWidth) return;
  distributionWidth = distributionPanel.clientWidth;
  renderDistribution();
}).observe(distributionPanel);
new MutationObserver(renderDistribution).observe(document.documentElement, {
  attributes: true,
  attributeFilter: ["data-theme"]
});
// In view once more of the panel shows than the controls at the column's foot.
new IntersectionObserver(([entry]) => {
  distributionInView = entry.isIntersecting;
  if (!distributionInView) return;
  if (distributionRequestDue) refreshDistribution(selectDistributionRequest(store.getState()));
  else if (distributionStale) scheduleDistributionRender();
}, { root: plotColumn, rootMargin: "0px 0px -60px 0px" }).observe(distributionPanel);

// The toolbar's rows change with its width and its fonts, not with where the
// Chart / Table switch stands, which changes only its height; so a width that
// has not changed asks for nothing, and placing the switch cannot loop.
let contextBarWidth = 0;
new ResizeObserver(([entry]) => {
  if (entry.contentRect.width === contextBarWidth) return;
  contextBarWidth = entry.contentRect.width;
  placeTermViewToggle(contextBar, termViewToggle, contribTools);
}).observe(contextBar);
document.fonts?.ready.then(() => placeTermViewToggle(contextBar, termViewToggle, contribTools));

function redrawChartToFit() {
  const drawn = svg.viewBox.baseVal;
  const box = chartSize(svg.clientWidth, svg.clientHeight);
  if (!svg.clientWidth || (box.width === drawn.width && box.height === drawn.height)) return;
  const preview = store.getState().view.preview;
  if (preview && preview.term === selectedTerm()) renderInteractionPreview(preview);
  else renderChartOnly();
}

bindToolRail({
  root: toolRail,
  onMode: (mode) => {
    const view = store.getState().view;
    const showContrib = mode === "zoom"
      ? view.showContrib
      : mode === "handles" && canShowContributions(currentTerm());
    if (view.mode === mode && view.showContrib === showContrib) return;
    stopContributionBuild();
    knotGestures?.reset();
    actions.patchView({ mode, showContrib });
  },
  onHelp: () => openHelp()
});
// Help sits in the app bar, outside the tool rail's own click handling.
helpAction.addEventListener("click", () => openHelp());

// The join a shaped range gets at its edges, kept across pages when storage
// allows; a term that cannot take it shows, and gets, the join it can.
let shapeJoinChoice = readShapeJoin();
function renderShapeJoin(term) {
  const joins = term?.shape?.joins;
  renderJoinToggle(
    shapeJoin, effectiveShapeJoin(shapeJoinChoice, joins), joins, term?.shape?.join_reason ?? null
  );
}
bindJoinToggle(shapeJoin, {
  onChange: (join) => {
    shapeJoinChoice = join;
    storeShapeJoin(join);
    renderShapeJoin(currentTerm());
  }
});
renderJoinToggle(shapeJoin, shapeJoinChoice);

async function loadState() {
  await actions.initialize();
}

async function executeStateMutation(path, payload) {
  return actions.executeStateMutation({
    name: mutationName(path, payload),
    path,
    payload
  });
}

function mutationName(path, payload) {
  if (path === "/op" && typeof payload.operation === "string") return payload.operation;
  return path.replace(/^\//, "") || "editor mutation";
}

function resetSummarySourceAfterInvalidatingEdit() {
  if (summarySource.value === "refit") {
    summarySource.value = "selected";
  }
}

function selectedTerm() {
  return selectActiveTermName(store.getState());
}

function currentTerm() {
  return selectRenderableTerm(store.getState());
}

function currentSelection() {
  return new Set(selectCurrentSelection(store.getState()));
}

function interactionMode() {
  return store.getState().view.mode;
}

function selectionAnchor() {
  return store.getState().view.selectionAnchor;
}

function setSelectionAnchor(anchor) {
  actions.patchView({ selectionAnchor: anchor });
}

function setSelectionSpan(span) {
  actions.patchView({ selectionSpan: span });
}

function setInteractionPreview(term, payload, selection) {
  store.update((state) => setPreviewTermState(state, term, payload, selection));
}

function clearInteractionPreview() {
  store.update((state) => {
    if (state.view.preview === null) return state;
    return patchViewState(state, { preview: null });
  });
}

function setZoom(term, range) {
  store.update((state) => patchViewState(state, {
    zoomByTerm: { ...state.view.zoomByTerm, [term]: range }
  }));
}

function clearZoom(term) {
  store.update((state) => {
    if (!(term in state.view.zoomByTerm)) return state;
    const zoomByTerm = { ...state.view.zoomByTerm };
    delete zoomByTerm[term];
    return patchViewState(state, { zoomByTerm });
  });
}

function activeGroupDisplayMode() {
  return selectGroupDisplayMode(store.getState());
}

function visualMode() {
  const view = store.getState().view;
  return view.mode === "zoom" && view.showContrib ? "handles" : view.mode;
}

function summaryNodes() {
  return {
    summarySource,
    get summaryLevelDisplay() {
      return selectSummaryLevelDisplay(store.getState());
    },
    refitOffset,
    reprofileTweedie,
    reprofileNb2,
    profileDialog,
    profileDialogTitle,
    profileDialogDescription,
    profileRun,
    profileOptions,
    profileTolerance,
    profileProgress,
    profileTraceStatus,
    profileTraceLegend,
    profileTracePlot,
    profileTraceTable,
    collapseLevels,
    ungroupLevels,
    summaryStatus,
    summaryNote,
    summaryFrame,
    summarySearchCount,
    summaryHeader,
    summaryModelChips,
    summaryTiles,
    summaryView
  };
}

// What the inspector shows of the summary; summary.js reapplies it on every
// render, so a refit or a new payload keeps the search.
function summaryView() {
  const state = store.getState();
  const snapshot = state.remote.snapshot;
  const terms = snapshot ? snapshot.terms : {};
  const names = Object.keys(terms);
  return {
    query: summaryQuery,
    termNames: names,
    filter: summaryFilter,
    currentTerm: selectActiveTermName(state),
    toggled: summaryToggled,
    edited: names.filter((name) => terms[name].edited === true),
    waiting: waitingCounts(snapshot?.pending ?? []),
    kinds: Object.fromEntries(
      names.map((name) => [name, terms[name].term_type || terms[name].kind || ""])
    )
  };
}

// What the summary reads from the state besides its payload: which terms
// carry hand edits and which wait for a refit.
function selectSummaryMarks(state) {
  const snapshot = state.remote.snapshot;
  if (!snapshot) return "";
  const edited = Object.keys(snapshot.terms).filter((name) => snapshot.terms[name].edited === true);
  return JSON.stringify([edited, waitingCounts(snapshot.pending ?? [])]);
}

function focusBusyAnnouncement() {
  if (!appBusyActive) return;
  if (profileDialog && appBusyOpener && profileDialog.contains(appBusyOpener)) {
    const parameter = profileDialog.dataset.parameter || "tweedie_p";
    const opener = parameter === "nb2_theta" ? reprofileNb2 : reprofileTweedie;
    if (opener) appBusyOpener = opener;
  }
  if (appBusyAnnouncement) {
    appBusyAnnouncement.focus({ preventScroll: true });
  }
}

if (profileDialogClose && profileDialog) {
  profileDialogClose.addEventListener("click", () => {
    if (typeof profileDialog.close === "function") {
      profileDialog.close();
    } else {
      profileDialog.removeAttribute("open");
    }
    focusBusyAnnouncement();
  });
}
if (profileDialog) {
  profileDialog.addEventListener("close", focusBusyAnnouncement);
}

async function runProfileFromDialog() {
  if (!profileDialog || editorOccupied()) return;
  const parameter = profileDialog.dataset.parameter || "tweedie_p";
  const label = parameter === "nb2_theta" ? "NB2 theta" : "Tweedie p";
  stopContributionBuild();
  let acceptedSnapshot = null;
  let uncertainMessage = null;
  const previousRevision = store.getState().remote.snapshot?.model_revision ?? -1;
  // The profile holds Python's lock for the whole search, so hold the editor as a refit
  // does: closing the dialog mid-run leaves the busy overlay up and blocks other changes.
  const result = await actions.holdEditor(
    {
      name: `Profiling ${label}`,
      detail: `Re-estimating ${label} on the current model`
    },
    async () => {
      summarySource.value = "selected";
      const payload = await runDistributionProfile(
        summaryNodes(),
        parameter,
        async () => {},
        {
          onUncertain: async (error) => {
            uncertainMessage = error instanceof Error
              ? error.message
              : "Profile status was lost.";
            acceptedSnapshot = await actions.initialize();
          }
        }
      );
      if (payload) {
        acceptedSnapshot = await actions.initialize();
      }
      return payload;
    }
  );
  if (result.ok && acceptedSnapshot) {
    if (acceptedSnapshot.notice) {
      actions.showNotice(acceptedSnapshot.notice);
    } else if (uncertainMessage) {
      actions.showNotice(
        acceptedSnapshot.model_revision !== previousRevision
          ? `${uncertainMessage} Reloaded the updated model state.`
          : `${uncertainMessage} Reconciled with Python.`
      );
    }
    if (acceptedSnapshot.model_revision !== previousRevision || result.value) {
      scheduleVisibleEvidence(acceptedSnapshot.model_revision, { immediate: true });
    }
  } else if (!result.ok && !result.skipped) {
    actions.showNotice(result.error.message);
  }
}

async function saveBlobToFile(blob, filename, fileType) {
  if (typeof window.showSaveFilePicker === "function" && window.isSecureContext) {
    try {
      const handle = await window.showSaveFilePicker({
        suggestedName: filename,
        types: [{ description: fileType.description, accept: fileType.accept }]
      });
      const writable = await handle.createWritable();
      await writable.write(blob);
      await writable.close();
      return `Saved ${filename}`;
    } catch (error) {
      if (error instanceof Error && error.name === "AbortError") return null;
    }
  }
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = filename;
  anchor.rel = "noopener";
  anchor.style.display = "none";
  document.body.append(anchor);
  anchor.click();
  setTimeout(() => {
    URL.revokeObjectURL(url);
    anchor.remove();
  }, 0);
  return `Downloaded ${filename}`;
}

if (
  !(exportAction instanceof HTMLElement) ||
  !(exportDialog instanceof HTMLDialogElement) ||
  !(exportDialogClose instanceof HTMLElement) ||
  !(exportDirectory instanceof HTMLInputElement) ||
  !(exportFilename instanceof HTMLInputElement) ||
  !(exportSave instanceof HTMLButtonElement) ||
  !(exportDownload instanceof HTMLButtonElement) ||
  !(exportStatus instanceof HTMLElement) ||
  !exportFormatInputs.every((input) => input instanceof HTMLInputElement)
) {
  throw new Error("Editor export dialog is incomplete");
}
// Inside a notebook cell the kernel runs on another machine, so its file
// manager would open there: the dialog saves to a kernel path and stops.
if (notebookHost && exportOpenDirectory instanceof HTMLElement) exportOpenDirectory.hidden = true;
// One editor can show in several notebook outputs. When another output
// changes the session, this one re-reads it, once for a burst of changes.
if (notebookHost) globalThis.superglmEditorHost.onRemoteChange = rereadSession;
bindExportDialog({
  client: editorClient,
  nodes: {
    action: exportAction,
    dialog: exportDialog,
    close: exportDialogClose,
    formatInputs: exportFormatInputs,
    filename: exportFilename,
    directory: exportDirectory,
    download: exportDownload,
    saveToKernel: exportSave,
    openDirectory: !notebookHost && exportOpenDirectory instanceof HTMLButtonElement
      ? exportOpenDirectory
      : null,
    status: exportStatus,
    pendingNote: exportPendingNote instanceof HTMLElement ? exportPendingNote : null,
    copy: exportCopy instanceof HTMLButtonElement ? exportCopy : null
  },
  saveBlobToFile,
  pendingCount: () => selectPendingSteps(store.getState()).length,
  finalFitAvailable: () => {
    const finalFit = store.getState().remote.snapshot?.final_fit;
    return Boolean(finalFit?.available && !finalFit.stale);
  }
});

/**
 * The server's reason the session does not offer `tool`, or null when it does.
 * A tool listed is neither requested nor offered.
 * @param {string} tool
 */
function toolOff(tool) {
  return store.getState().remote.snapshot?.unavailable?.[tool] ?? null;
}

// A session tool the model does not offer: its export format and its controls
// are disabled, hovering them says why in the server's words, and its evidence
// panel shows that sentence instead of asking for it.
function renderSessionAvailability(unavailable) {
  for (const input of exportFormatInputs) {
    const reason = unavailable[`export_${input.value}`];
    if (reason === undefined) continue;
    input.disabled = Boolean(reason);
    const card = input.closest("label");
    if (!card) continue;
    if (reason) card.title = reason;
    else card.removeAttribute("title");
  }
  offerControl(refitOffset, unavailable.refit_offset);
  summaryLevelDisplayInputs.forEach((input) => offerControl(input, unavailable.summary));
  offerControl(termViewToggle.querySelector('[data-term-view="table"]'), unavailable.rating_table);
  if (unavailable.rating_table && store.getState().view.termView === "table") {
    actions.patchView({ termView: "chart" });
  }
  renderMetricsEvidence(store.getState().request.evidence.metrics);
  renderSummaryEvidence(store.getState().request.evidence.summary);
}

/**
 * Disable `control` while `reason` says the session does not offer it, with
 * the reason as its hover text; its own hover text comes back when it is offered.
 * @param {Element|null} control @param {string|undefined} reason
 */
function offerControl(control, reason) {
  if (!(control instanceof HTMLButtonElement || control instanceof HTMLInputElement)) return;
  control.disabled = Boolean(reason);
  const data = control.dataset;
  if (data.popoverBody === undefined && data.offeredBody === undefined) {
    if (reason) control.title = reason;
    else control.removeAttribute("title");
    return;
  }
  if (data.offeredBody === undefined) data.offeredBody = data.popoverBody;
  data.popoverBody = reason || data.offeredBody;
}

/**
 * An evidence panel for a tool the session does not offer: the server's
 * sentence in muted text, not busy, and no Retry.
 * @param {string} reason @param {HTMLElement} frame @param {HTMLElement} statusNode
 * @param {HTMLElement|null} retryButton @param {string} className
 */
function renderToolOff(reason, frame, statusNode, retryButton, className) {
  frame.setAttribute("aria-busy", "false");
  frame.dataset.freshness = "unavailable";
  const note = document.createElement("div");
  note.className = className;
  note.textContent = reason;
  frame.replaceChildren(note);
  statusNode.dataset.freshness = "unavailable";
  statusNode.textContent = "";
  if (retryButton) retryButton.hidden = true;
}

async function refreshMetricsView() {
  if (toolOff("metrics")) return;
  await actions.refreshEvidence("metrics", "/metrics", {
    metric: "deviance",
    source: "in_force"
  });
}

function summaryRequestPayload() {
  return {
    source: summarySource.value,
    level_display: selectSummaryLevelDisplay(store.getState())
  };
}

async function refreshSummaryView() {
  if (toolOff("summary")) return;
  await actions.refreshEvidence("summary", "/summary", summaryRequestPayload());
}

// A report the page holds for this model is drawn again from the page; one it
// lacks, or holds lapsed or failed, is asked of Python.
function refreshVisibleReports() {
  actions.askVisibleReports();
}

function scheduleVisibleEvidence(
  revision,
  { immediate = false, summaryCommitted = false, onlyStale = false } = {}
) {
  const state = store.getState();
  if (state.remote.snapshot?.model_revision !== revision) return;
  if (!onlyStale) resetSummarySourceAfterInvalidatingEdit();
  for (const panel of selectVisibleEvidencePanels(state, { summaryCommitted })) {
    if (isReportName(panel) || isGraphEvidenceKey(panel)) continue;
    if (onlyStale && !selectEvidenceNeedsRefresh(state, panel)) continue;
    if (panel === "metrics") {
      actions.schedulePanelEvidence(
        panel,
        "/metrics",
        { metric: "deviance", source: "in_force" },
        { immediate }
      );
    } else {
      actions.schedulePanelEvidence(
        panel,
        "/summary",
        summaryRequestPayload(),
        { immediate }
      );
    }
  }
  actions.askVisibleReports({ immediate, onlyStale });
}

function scheduleVisibleEvidenceCatchUp() {
  const revision = store.getState().remote.snapshot?.model_revision;
  if (revision === undefined) return;
  scheduleVisibleEvidence(revision, { immediate: true, onlyStale: true });
}

// A structural change waits: Python builds it and keeps it, drawn on the
// chart, until Refit applies every waiting change in one fit. Nothing is
// fitted, so nothing blocks the page. With "Refit after every structural
// change" on in Settings, /stage also refits at once: one step, which one
// Undo takes back.
async function runStructuralChange(descriptor) {
  const { keepReference, refitEveryChange } = loadSettings();
  if (refitEveryChange) {
    return runStructuralRefit({
      ...descriptor,
      payload: { ...descriptor.payload, refit: true, keep_reference: keepReference }
    });
  }
  if (editorOccupied()) return null;
  stopContributionBuild();
  const result = await actions.executeStructuralMutation({
    ...descriptor,
    blocking: false,
    payload: {
      ...descriptor.payload,
      keep_reference: keepReference,
      level_display: selectSummaryLevelDisplay(store.getState())
    }
  });
  return result.ok ? result.envelope : null;
}

// Whether a change is running and the one asked for must wait for it, which the
// status line says. An error from an earlier change does not hold the editor: the
// state was read back from Python when it failed, and the next change clears its banner.
function editorOccupied() {
  const occupied = appBusyActive || store.getState().request.mutation.status === "running";
  if (occupied) sayHeld();
  return occupied;
}

function sayHeld() {
  statusNode.textContent = CHANGE_RUNNING;
}

// The Refit button and its R shortcut come here.
async function refitPending() {
  const count = selectPendingSteps(store.getState()).length;
  if (count === 0) return null;
  return runStructuralRefit(refitPendingTransition(count));
}

// A Refit running when the page loads, or that another page started: this one waits for it
// too. The Assess window, which changes nothing, only re-reads its end.
function followRefit(job) {
  if (assessWindow || job.cancel_requested || store.getState().request.mutation.job?.job_id === job.job_id) return;
  const count = selectPendingSteps(store.getState()).length;
  void runStructuralRefit(refitPendingTransition(count, { job_id: job.job_id }));
}

document.getElementById("refitStop").addEventListener("click", () => {
  const { job } = store.getState().request.mutation;
  if (job) editorClient.jobCancel(job.job_id).catch((error) => actions.showNotice(error.message));
});

// A structural step loses nothing: Undo puts back the state before it, edits
// included, so it runs without asking.
async function runStructuralRefit(descriptor) {
  if (editorOccupied()) return { ok: false, skipped: true };
  stopContributionBuild();
  const operationStart = performance.now();
  const requestStart = performance.now();
  const milestones = {
    operationStart,
    requestStart,
    requestEnd: requestStart,
    commitEnd: requestStart,
    paintEnd: requestStart
  };
  const result = await actions.executeStructuralMutation({
    ...descriptor,
    payload: {
      ...descriptor.payload,
      level_display: selectSummaryLevelDisplay(store.getState())
    },
    onRequestSettled: () => {
      milestones.requestEnd = performance.now();
    },
    onPrimaryCommitted: () => {
      summarySource.value = "selected";
      milestones.commitEnd = performance.now();
    },
    onPaintSettled: () => {
      milestones.paintEnd = performance.now();
    }
  });
  if (!result.ok) return null;
  const envelope = result.envelope;
  const timing = clientTransitionTiming(envelope, milestones);
  showTimingStatus(envelope.summary, timing);
  return envelope;
}

function setAppBusy(active, title = "Working...", detail = "") {
  if (!appShell || !appBusyOverlay) return;
  const starting = active && !appBusyActive;
  const stopping = !active && appBusyActive;
  if (starting) {
    const focused = document.activeElement;
    appBusyOpener = focused instanceof Element &&
      focused !== document.body &&
      typeof focused.focus === "function"
      ? focused
      : null;
  }
  if (appBusyTimer !== null) {
    clearInterval(appBusyTimer);
    appBusyTimer = null;
  }
  for (const region of [appBar, contextBar, editorView, riskView, assessView]) {
    if (region) region.toggleAttribute("inert", active);
  }
  appBusyActive = active;
  appShell.classList.toggle("is-busy", active);
  appShell.setAttribute("aria-busy", String(active));
  appBusyOverlay.hidden = !active;
  if (!active) {
    const opener = appBusyOpener;
    appBusyOpener = null;
    if (stopping) restoreFocusAfterBusy(opener);
    return;
  }
  const message = detail || "Refitting model";
  if (starting) {
    if (appBusyTitle) appBusyTitle.textContent = title;
    if (appBusyMessage) appBusyMessage.textContent = message;
    if (appBusyAnnouncement) appBusyAnnouncement.focus({ preventScroll: true });
  }
  appBusyStarted = performance.now();
  const update = () => {
    const elapsed = performance.now() - appBusyStarted;
    if (appBusyDetail) {
      appBusyDetail.textContent = `${formatMilliseconds(elapsed)} elapsed`;
    }
  };
  update();
  appBusyTimer = window.setInterval(update, 250);
}

function restoreFocusAfterBusy(opener) {
  // In Assess the Editor's controls are hidden: the entry open in its list takes focus, else
  // its tab.
  const fallbacks = editorView?.hidden
    ? [assessRows?.querySelector('[aria-current="true"]'), document.getElementById("assessTab")]
    : [featureListNodes.search, inspectorToggle];
  for (const candidate of [opener, ...fallbacks]) {
    if (!candidate || !candidate.isConnected || typeof candidate.focus !== "function") continue;
    candidate.focus({ preventScroll: true });
    if (document.activeElement === candidate) return;
  }
}

if (new URLSearchParams(window.location.search).get("test") === "1") {
  window.__superglmTest = Object.freeze({
    setAppBusy,
    mutationStatus: () => store.getState().request.mutation.status,
    // Each zoomed check's domain as drawn, on the rows its evidence reads.
    checkZoom: () => Object.fromEntries(CHECK_REPORTS.flatMap((report) => {
      const domain = checkDomain(store.getState(), report);
      return domain ? [[report, domain]] : [];
    })),
    currentImpact: () => selectCurrentTerm(store.getState())?.impact
  });
}

function showTimingStatus(payload, timing) {
  if (!timing) return;
  latestTransitionTiming = timing;
  latestTimingNote = payload.note || "";
  if (summaryStatus) {
    summaryStatus.textContent = `Refit completed in ${formatMilliseconds(timing.client_total_ms)}`;
  }
  renderTimingReadout();
  if (summaryNote) summaryNote.textContent = payload.note || "";
}

// Settings › Request timings: the last refit's and each panel's durations.
function renderTimingReadout() {
  if (!settingsTiming) return;
  const sections = [];
  if (latestTransitionTiming) sections.push(formatTimingDetails(latestTransitionTiming));
  const evidenceDetails = formatEvidenceTimingDetails(evidenceTiming.durations());
  if (evidenceDetails) sections.push(evidenceDetails);
  const details = sections.filter(Boolean).join(" · ");
  settingsTiming.textContent = latestTimingNote && details
    ? `${latestTimingNote} · ${details}`
    : latestTimingNote || details;
}

function formatTimingDetails(timing) {
  const parts = [];
  if (Number.isFinite(Number(timing.server_total_ms))) {
    parts.push(`server ${formatMilliseconds(timing.server_total_ms)}`);
  }
  if (Number.isFinite(Number(timing.fit_ms))) {
    parts.push(`fit ${formatMilliseconds(timing.fit_ms)}`);
  }
  if (Number.isFinite(Number(timing.summary_ms))) {
    parts.push(`summary ${formatMilliseconds(timing.summary_ms)}`);
  }
  if (Number.isFinite(Number(timing.client_request_ms))) {
    parts.push(`request ${formatMilliseconds(timing.client_request_ms)}`);
  }
  if (Number.isFinite(Number(timing.client_commit_ms))) {
    parts.push(`DOM commit ${formatMilliseconds(timing.client_commit_ms)}`);
  }
  if (Number.isFinite(Number(timing.client_paint_ms))) {
    parts.push(`paint ${formatMilliseconds(timing.client_paint_ms)}`);
  }
  return parts.length ? `Timing: ${parts.join(", ")}` : "";
}

function formatEvidenceTimingDetails(durations) {
  const parts = Object.entries(durations).map(
    ([panel, duration]) => `${panel} ${formatMilliseconds(duration)}`
  );
  return parts.length ? `Evidence: ${parts.join(", ")}` : "";
}

function formatMilliseconds(value) {
  const number = Number(value);
  if (!Number.isFinite(number)) return "";
  if (number < 1000) return `${Math.round(number)} ms`;
  return `${(number / 1000).toFixed(2)} s`;
}

// The one writer of the view on screen, beside a retarget, which takes the view of the graph it
// moves along (state/graph_choice.js). Leaving the overview closes its choice of graphs.
function moveView(view) {
  const activeView = openableView(view, { assessWindow });
  actions.patchView({ activeView });
  if (activeView !== "assess") store.update((state) => withPicker(state, { type: "close" }));
  if (activeView === "editor") scheduleVisibleEvidenceCatchUp();
  else refreshVisibleReports();
}

// Open a view: a view that draws a body asked on open asks it here, as opening it is the
// analyst's act. A reading guide's link only moves the view (openGuide).
async function showView(view) {
  moveView(view);
  askOpenView();
}

// Ask the body the open graph's large view draws, where it is asked on open (api/contracts.js
// `ON_OPEN_REPORTS`): opening the view, choosing a mode that draws one, Update and a retarget.
function askOpenView() {
  void actions.askShownOnOpen();
}

function renderAppView(activeView) {
  const tab = tabOf(activeView);
  editorView.hidden = tab !== "editor";
  riskView.hidden = tab !== "risk";
  assessView.hidden = tab !== "assess";
  assessOverview.hidden = activeView !== "assess";
  reportPanel.hidden = !isReportView(activeView);
  checkPanel.hidden = !isGraphView(activeView);
  assessView.dataset.view = activeView;
  // Cross-validation and Smoothing search lay the panel out their own way (cv.css).
  reportPanel.dataset.report = activeView;
  assessList.render(activeView, assessListChecks(store.getState()));
}

// Whether `view` is a graph's large view: a default check's, or an added graph's.
function isGraphView(view) {
  return isCheckReport(view) || isAddedGraphKey(view);
}

// Each report's and graph's evidence, by its key, as the cards and the list read it.
function evidenceByKey(state) {
  return { ...state.request.evidence, ...state.request.graphEvidence };
}

// The Assess list's groups with the graphs shown, by the model's inputs.
function listGroups(state) {
  const inputs = selectCheckInputs(state).map((input) => input.name);
  return assessGroups(state.view.graphChoice, selectOfferedGraphs(state), inputs);
}

// The graphs shown that left their band, read from their own evidence alone.
function flaggedGraphs(state) {
  const shown = selectShownGraphs(state);
  return flaggedChecks(Object.fromEntries(shown.map((key) => [key, evidenceAt(state, key)])), shown);
}

// Whether "+" and the list's Add a graph row are offered.
function graphAddable(state) {
  const inputs = selectCheckInputs(state).map((input) => input.name);
  return canChangeGraphs && canAddGraph(state.view.graphChoice, selectOfferedGraphs(state), inputs);
}

// The checks the model offers, the graphs shown and those of them flagged, and whether a graph
// can be added, as the Assess list shows them.
function assessListChecks(state) {
  return {
    offered: selectOfferedChecks(state),
    flagged: flaggedGraphs(state),
    groups: listGroups(state),
    addable: graphAddable(state)
  };
}

// What the list draws from, as a short key that every store update can afford to compare.
function assessListKey(state) {
  return [selectShownGraphs(state).join("\n"), flaggedGraphs(state).join("\n"), graphAddable(state)].join("|");
}

function renderOverview() {
  const state = store.getState();
  const offered = selectOfferedChecks(state);
  const shown = selectShownGraphs(state);
  const evidence = evidenceByKey(state);
  const compare = compareSwitch(evidence, shown, state.view.compareOriginal, state.remote.snapshot);
  renderCompareSwitch(overviewCompare, compare);
  const highlight = state.view.highlightOutside;
  renderHighlightSwitch(overviewHighlight, highlight, shown.length > 0);
  const graphs = selectOfferedGraphs(state);
  const inputs = selectCheckInputs(state);
  const plus = { shown: graphAddable(state), open: state.view.picker.state !== "closed" };
  const options = {
    offered, groups: listGroups(state), compare: compare.checked, highlight, removable: canChangeGraphs,
    off: state.remote.snapshot?.unavailable ?? {}, splice: state.remote.snapshot?.splice !== undefined
  };
  drawOverview(assessCards, overviewGroups(evidence, options), plus);
  const suggestions = thresholdSuggestions(state);
  renderGraphPicker(graphPicker, pickerModel(state.view.picker, { choice: state.view.graphChoice, offered: graphs, inputs, suggestions }));
  popovers.anchorUpdated();
}

// The thresholds Mean reliability's answer suggests for Exceedance reliability; none until it is in.
function thresholdSuggestions(state) {
  const payload = checkPayload(evidenceAt(state, "check_mean"));
  const body = payload?.available && payload.models.edited.available ? payload.models.edited : null;
  const suggested = body?.response?.suggested;
  return Array.isArray(suggested) ? suggested.filter(Number.isFinite) : [];
}

function checkFrameSize() {
  return { width: checkFrame.clientWidth, height: checkFrame.clientHeight };
}

// The domain `report` is drawn at: its viewport, on the rows its evidence reads. An added graph
// is drawn whole.
function checkDomain(state, report) {
  if (!isCheckReport(report)) return null;
  return viewportDomain(state.view.checkViewport[report], splitOf(checkPayload(state.request.evidence[report])));
}

// Draw the open check from the evidence the page holds; it asks Python for nothing. The check
// drawing (views/check_drawing.js, bound below) holds what is drawn, and closes when no check is
// open.
function renderCheckPanel() {
  const state = store.getState();
  const activeView = state.view.activeView;
  if (!isGraphView(activeView) || checkPanel.hidden) {
    checkDrawing.close();
    readingGuide.sync();
    popovers.anchorUpdated();
    return;
  }
  // The switch reads the check on screen: only it is asked again after an edit or an Undo here.
  const held = isCheckReport(activeView) ? selectOfferedChecks(state).includes(activeView) : selectShownGraphs(state).includes(activeView);
  const shown = held ? [activeView] : [];
  // What the view draws: its own evidence, or in Edit against fit's By threshold mode its facet's.
  const drawnFrom = drawnKey(state, activeView);
  const drawnKind = sceneKindOf(drawnFrom);
  const evidence = evidenceAt(state, drawnFrom);
  const compare = compareSwitch({ [activeView]: evidenceAt(state, activeView) }, shown, state.view.compareOriginal, state.remote.snapshot);
  // An added graph's inputs are selects in the header. Any graph the choice holds can be removed
  // here, an added one whose input the model lacks too; a default the model does not offer cannot.
  const graph = isAddedGraphKey(activeView) ? parseGraphKey(activeView) : null;
  renderGraphInputs(checkInputs, graph, selectCheckInputs(state), canChangeGraphs);
  const removable = holdsGraph(state.view.graphChoice, activeView) && (isAddedGraphKey(activeView) || held);
  checkRemove.hidden = !removable || !canChangeGraphs;
  // Edit against fit draws the edit and the fit on its own (compareSwitch hides the switch), and
  // is never orange: it has no Highlight either.
  const ownPair = kindOf(activeView) === "check_compare";
  renderCompareSwitch(checkCompare, compare);
  const highlight = state.view.highlightOutside;
  renderHighlightSwitch(checkHighlight, highlight, shown.length > 0 && !ownPair, drawnKind);

  checkPanel.dataset.report = activeView;
  checkFrame.setAttribute("aria-busy", evidence.status === "updating" || evidence.status === "queued" ? "true" : "false");
  checkFrame.dataset.freshness = evidence.status;
  const payload = checkPayload(evidence);
  const drawn = payload?.report === drawnKind ? payload : null;
  // The header's controls read the graph's own body, which says which modes it has.
  const own = drawnFrom === activeView ? payload : checkPayload(evidenceAt(state, activeView));
  const mode = state.view.compareView;
  renderMeanControls(checkMeanControls, meanControls(kindOf(activeView), graph?.inputs ?? [], {
    payload: own?.report === kindOf(activeView) ? own : null, view: mode, suggestions: thresholdSuggestions(state),
    columns: selectSplitColumns(state), editable: canChangeGraphs, reading: state.view.thresholdReading
  }));
  renderCheckNotes(checkNotes, checkNotesMarkup(drawnKind, drawn, mode));
  // Home shows a zoomed check whole; a graph that does not zoom has none.
  checkHome.hidden = shown.length === 0 || !ZOOMING_GRAPHS.includes(kindOf(activeView));
  if (drawnKind === "check_threshold_calibration" || drawnKind === "check_compare_threshold") {
    // A body asked on open is never asked again by itself: its view says when it is computing,
    // and offers Update once an edit leaves it from before that edit.
    const status = onOpenStatus(drawnKind, evidence, evidenceTiming.durations()[drawnKind], state.remote.snapshot?.response_kind);
    checkFreshness.dataset.freshness = evidence.status;
    checkFreshness.textContent = status.text;
    checkRetry.hidden = !status.retry;
    checkUpdate.hidden = !status.update;
    checkProgress.hidden = !status.busy;
  } else {
    checkUpdate.hidden = true;
    checkProgress.hidden = true;
    renderEvidenceFreshness(evidence, {
      statusNode: checkFreshness,
      retryButton: checkRetry,
      loading: "Loading check...",
      updating: "Updating check...",
      stale: "Check may be stale.",
      error: CHECK_UNANSWERED
    });
  }
  readingGuide.sync();
  // Everything around the frame is written before the frame is measured, so the plot is drawn
  // once, at the size they leave it.
  renderCheckHeading(checkNodes, drawnFrom, drawn, compare.checked);
  const { width, height } = checkFrameSize();
  const domain = checkDomain(state, activeView);
  checkDrawing.draw(drawnFrom, drawn, {
    compare: compare.checked, highlight, width, height, domain, mode, reading: state.view.thresholdReading
  });
  popovers.anchorUpdated();
}

function renderChartWorkspace() {
  const editorState = store.getState();
  const snapshot = editorState.remote.snapshot;
  if (!snapshot) return;
  const view = editorState.view;
  // The controls that act on a term are hidden while an interaction is shown (shell.css).
  plotColumn.dataset.feature = view.feature.kind;
  if (view.feature.kind === "interaction") {
    renderInteractionWorkspace(snapshot.interactions[view.feature.name], view.mode);
    return;
  }
  ciToggle.setAttribute("aria-pressed", String(view.showCi));
  renderFreeLevelsToggle(snapshot);
  renderUnsmoothedToggle(snapshot);
  const selected = selectedTerm();
  const term = currentTerm();
  if (!term) return;
  if (selected !== renderedTerm) {
    renderedTerm = selected;
    stopContributionBuild();
    knotGestures?.reset();
  }
  if (applyTermDefaults(term)) return;
  const tableView = renderTermView(view.termView);
  const selection = view.preview && view.preview.term === selected
    ? new Set(view.preview.selection)
    : currentSelection();
  statusNode.classList.remove("is-error");
  if (updateHandleCount(term)) return;
  const knotTool = offeredKnotTool(term);
  renderToolRail(toolRail, {
    mode: view.mode,
    handlesAvailable: Boolean(term.controls),
    handlesReason: term.spline_view?.reason ?? null,
    knotsAvailable: knotTool.available,
    knotsReason: knotTool.reason
  });
  renderKnotControls(term, view.mode === "knots" && knotTool.available);
  updateGroupDisplayControl(term);
  updateNewLevelsControl(term);
  updateCollapseAction(term, selection);
  updateShapeActions(term, selection);
  updateRuleActions(term, selection);
  updateResetOrderAction(term);
  if (!tableView) drawChart(term, selection, chartContext);
  const collapsedOriginalNote = selectionContextNote(term);
  renderContextBar(
    {
      nameNode: termNameNode,
      kindNode: termKind,
      edfNode: termEdf,
      referenceNode: termReference,
      ruleNode: termRule,
      statusNode
    },
    {
      name: selected,
      term,
      selectionSize: selection.size,
      note: collapsedOriginalNote,
      pendingCount: selectPendingSteps(editorState).length,
      range: selectionSpanRange(term, selection, chartContext)
    }
  );
  renderKnotStatusLine();
  placeTermViewToggleOnChange();
  renderDistribution();
}

// An interaction is looked at, never edited: the tools that edit are off with this sentence.
const NOT_EDITED = "An interaction is not edited by hand. Its rules are set from the palette.";

// An interaction's view: its chart, the tool rail with nothing that edits, and the context bar
// naming it, its kind, its reference band and its rules.
function renderInteractionWorkspace(shown, mode) {
  // Leaving a term ends what ran on it, as moving to another term does.
  if (renderedTerm !== null) {
    renderedTerm = null;
    stopContributionBuild();
    knotGestures?.reset();
  }
  renderToolRail(toolRail, {
    mode, handlesAvailable: false, handlesReason: NOT_EDITED, knotsReason: NOT_EDITED, moveReason: NOT_EDITED
  });
  renderTermView("chart");
  drawInteraction(shown);
  termNameNode.textContent = shown.title;
  termKind.textContent = shown.kind;
  termReference.hidden = false;
  termReference.textContent = `reference ${shown.band_label} ${bandText(shown.reference)}`;
  renderRuleChip(termRule, shown);
  statusNode.classList.remove("is-error");
  statusNode.textContent = `${shown.bands.length} bands of ${shown.band_label}`;
  placeTermViewToggleOnChange();
}

function drawInteraction(shown) {
  const state = store.getState();
  drawInteractionChart(shown, {
    svg, selectionMenu, zoom: state.view.zoomByTerm[zoomKey(state.view.feature)] ?? null
  });
}

// The interaction the chart shows, read from the view value; null while a term is shown.
function shownInteraction() {
  const { view, remote } = store.getState();
  return view.feature.kind === "interaction" ? remote.snapshot?.interactions?.[view.feature.name] ?? null : null;
}

// The switch's place depends on what the toolbar holds, and its own observer follows its width.
// Measuring forces a layout of the page, too much for each step of a zoom that changes neither.
let placedToolbar = null;
function placeTermViewToggleOnChange() {
  const toolbar = [
    contextBar.textContent,
    contextBar.querySelectorAll("[hidden]").length,
    plotColumn.classList.contains("is-table-view")
  ].join("|");
  if (toolbar === placedToolbar) return;
  placedToolbar = toolbar;
  placeTermViewToggle(contextBar, termViewToggle, contribTools);
}

// A grouped term drawn collapsed: its axis is not the one its knots sit on.
function displayCollapsed(term) {
  return activeGroupDisplayMode() === "collapsed" &&
    Boolean(term.group_display && term.group_display.available && term.group_display.collapsed);
}

// The Knots tool as the session offers it: a session that offers no change that
// refits (a splice's) offers no knots, with its sentence as the reason.
function offeredKnotTool(term) {
  return sessionKnotTool(selectStructuralOff(store.getState()), knotToolState(term, displayCollapsed(term)));
}

function knotsModeOn(term = currentTerm()) {
  return store.getState().view.mode === "knots" && Boolean(term) &&
    offeredKnotTool(term).available;
}

// The knots chip shows in every mode; the knot controls, and the chart's
// focus for the arrow keys, only in Knots mode.
function renderKnotControls(term, knotsOn) {
  renderKnotChip(termKnots, term);
  renderKnotBar(knotBarNodes, term, knotsOn);
  if (knotsOn) svg.setAttribute("tabindex", "0");
  else svg.removeAttribute("tabindex");
}

// In Knots mode the status line says what each gesture does, or why the
// last one did nothing.
function renderKnotStatusLine() {
  const term = currentTerm();
  if (!knotGestures || !knotsModeOn(term)) return;
  renderKnotStatus(statusNode, {
    message: knotGestures.message(),
    evenOnly: Boolean(term.knots.even_only)
  });
}

// One knot change, staged like every structural change; true once it is.
async function stageKnotChange(params) {
  if (knotChangeHeld()) return false;
  const result = await runStructuralChange(stageKnots(selectedTerm(), params));
  return Boolean(result && result.state);
}

// One basis change, staged like every structural change.
async function stageBasisChange(params) {
  if (knotChangeHeld()) return false;
  const result = await runStructuralChange(stageBasis(selectedTerm(), params));
  return Boolean(result && result.state);
}

// While another change runs a knot or basis change is not sent; the status
// line says so rather than letting it vanish.
function knotChangeHeld() {
  const held = editorOccupied();
  knotGestures?.say(held ? CHANGE_RUNNING : null);
  return held;
}

// Table puts the term's rating-table block where the chart was; the chart
// keeps its mode, zoom and selection for when Chart comes back.
function renderTermView(termView) {
  const tableView = termView === "table";
  renderTermViewToggle(termViewToggle, termView);
  plotColumn.classList.toggle("is-table-view", tableView);
  // An SVG element has no `hidden` property; the attribute is what CSS hides.
  svg.toggleAttribute("hidden", tableView);
  ratingTableFrame.hidden = !tableView;
  if (tableView) stopContributionBuild();
  return tableView;
}

let ratingTableSequence = 0;

function selectRatingTableRequest(state) {
  return {
    table: state.view.termView === "table",
    term: selectActiveTermName(state),
    revision: selectModelRevision(state)
  };
}

function sameRatingTableRequest(next, previous) {
  return next.table === previous.table &&
    next.term === previous.term &&
    next.revision === previous.revision;
}

// One request per term and model revision while Table is shown; a reply
// that a newer request has overtaken is dropped.
async function refreshRatingTable({ table, term, revision }) {
  if (!table || !term || revision < 0) return;
  const sequence = ++ratingTableSequence;
  renderRatingTable(ratingTableFrame, ratingTableMessage(term, RATING_TABLE_LOADING));
  let model;
  try {
    model = ratingTableModel(await editorClient.ratingTable(term));
  } catch {
    model = ratingTableMessage(term, RATING_TABLE_FAILED);
  }
  if (sequence === ratingTableSequence) renderRatingTable(ratingTableFrame, model);
}

// The distribution panel, SuperLSS sessions only: the last payload drawn and
// the line on it, which the panel's controls change and which carries over
// from one feature to the next.
let distributionPayload = null;
let distributionLine = null;
let distributionSequence = 0;
let distributionFrame = 0;
// The request key the drawn payload answered. While a curve is dragged the panel draws the
// predictors the drag implies, computed in the browser, and only against a payload that answers
// the current key: a drag that starts while a refetch is due leaves the panel as it is. The
// commit's new key refetches the panel once and that reply replaces the preview; a drag that
// ends with the key unchanged goes back to the payload's edited predictors.
let distributionPayloadRequest = null;
let distributionPreview = null;
let distributionDrawn = null;
// Whether the panel still shows that drawing: a request's message, put over it, is not it.
let distributionShown = false;
let distributionStale = false;
let distributionInView = false;
// Each feature's reply for the model and chart in force, so going back to a feature
// asks again only after an edit. Below the fold the request waits to be scrolled to.
const distributionReplies = new Map();
let distributionRepliesFor = "";
let distributionRequestDue = false;

// The editor state of a SuperLSS session lists the tools it does not offer; a
// SuperGLM state has no such list.
function isLssSession(snapshot) {
  return snapshot?.unavailable !== undefined;
}

function selectDistributionRequest(state) {
  const snapshot = state.remote.snapshot;
  return {
    lss: isLssSession(snapshot),
    term: selectActiveTermName(state),
    generation: snapshot?.chart_generation ?? 0,
    revision: selectModelRevision(state)
  };
}

function sameDistributionRequest(next, previous) {
  return next.lss === previous.lss &&
    next.term === previous.term &&
    next.generation === previous.generation &&
    next.revision === previous.revision;
}

// One request per feature and chart generation; a reply that a newer request
// has overtaken is dropped. A server refusal shows its own message, which says
// what to change. A superseded reply or a failure to answer shows a message
// with Retry, as the evidence panels do, and Retry asks again for the
// feature in view.
async function refreshDistribution(request) {
  const { lss, term, revision } = request;
  // An interaction shown names no term, and has no distribution of its own.
  const shown = lss && Boolean(term);
  plotColumn.classList.toggle("has-distribution", shown);
  distributionPanel.hidden = !shown;
  if (!shown || revision < 0) return;
  const sequence = ++distributionSequence;
  const repliesFor = `${request.generation}:${revision}`;
  if (repliesFor !== distributionRepliesFor) {
    distributionReplies.clear();
    distributionRepliesFor = repliesFor;
  }
  // The first draw gives the column its height, so it does not wait.
  distributionRequestDue = distributionDrawn !== null && !distributionInView;
  if (distributionRequestDue) return;
  let response = distributionReplies.get(term) ?? null;
  let failure = null;
  if (!response) {
    if (!distributionPayload) showDistributionMessage(DISTRIBUTION_LOADING);
    try {
      response = await editorClient.distribution(term);
    } catch (error) {
      failure = distributionFailure(error);
    }
    if (sequence !== distributionSequence) return;
    if (response && response.status !== "superseded") distributionReplies.set(term, response);
  }
  distributionPreview = null;
  if (!failure && response?.status === "superseded") {
    failure = { message: DISTRIBUTION_SUPERSEDED, retry: true };
  }
  if (!failure && !response) failure = { message: DISTRIBUTION_FAILED, retry: true };
  if (failure) {
    distributionPayload = null;
    showDistributionMessage(failure.message, failure.retry ? retryDistribution : null);
    return;
  }
  distributionPayload = response;
  distributionPayloadRequest = request;
  distributionLine ??= defaultLineState(response);
  renderDistribution();
}

// A request's message takes the drawing's place, so the same inputs draw again after it.
function showDistributionMessage(message, onRetry = null) {
  distributionShown = false;
  renderDistributionMessage(distributionPanel, message, onRetry);
}

function retryDistribution() {
  refreshDistribution(selectDistributionRequest(store.getState()));
}

// One panel draw per animation frame, however many changes arrive in it.
function scheduleDistributionRender() {
  if (distributionFrame) return;
  distributionFrame = requestAnimationFrame(() => {
    distributionFrame = 0;
    renderDistribution();
  });
}

const distributionHandlers = {
  onChange(next) {
    distributionLine = next;
    scheduleDistributionRender();
    scheduleRiskRender();
  }
};

// The Explain tab, SuperLSS sessions only: the whole distribution of each risk held. The store
// holds the risks; the controller asks for them and holds what is drawn; the tab and the
// distribution panel read one line.
const riskController = createRiskController({ client: editorClient, draw: scheduleRiskRender });
let riskFrame = 0;
let riskSize = { width: 0, height: 0 };

function selectRiskWant(state) {
  const snapshot = state.remote.snapshot;
  return {
    active: isLssSession(snapshot) && state.view.activeView === "risk",
    generation: snapshot?.chart_generation ?? 0,
    revision: selectModelRevision(state),
    profiles: state.view.risks
  };
}

function sameRiskWant(next, previous) {
  return next.active === previous.active &&
    next.generation === previous.generation &&
    next.revision === previous.revision &&
    next.profiles === previous.profiles;
}

// One draw per animation frame, however many changes arrive in it.
function scheduleRiskRender() {
  if (riskFrame) return;
  riskFrame = requestAnimationFrame(() => {
    riskFrame = 0;
    renderRisk();
  });
}

function patchRisks(risks) {
  actions.patchView({ risks });
}

const riskHandlers = {
  onValue(id, column, value) {
    patchRisks(withRiskValue(store.getState().view.risks, id, column, value));
  },
  // A new risk is a training row drawn at random, so its curve is its own; where the server
  // does not answer, it is a copy of the selected risk.
  async onAdd() {
    const values = await riskController.bookRow();
    patchRisks(withRiskAdded(store.getState().view.risks, values ?? undefined));
  },
  onCopy(id) {
    patchRisks(withRiskAdded(withRiskSelected(store.getState().view.risks, id)));
  },
  onRemove(id) {
    patchRisks(withRiskRemoved(store.getState().view.risks, id));
  },
  onSelect(id) {
    const risks = store.getState().view.risks;
    const next = withRiskSelected(risks, id);
    if (next !== risks) patchRisks(next);
  },
  onReset(id) {
    patchRisks(withRiskValues(store.getState().view.risks, id, {}));
  },
  async onBookRow(id) {
    const values = await riskController.bookRow();
    if (values) patchRisks(withRiskValues(store.getState().view.risks, id, values));
    else actions.showNotice("A row could not be read from the book: the editor's server did not answer. Try again.");
  },
  onLine: (next) => distributionHandlers.onChange(next),
  onRetry: () => riskController.retry()
};

// The view draws inside an animation frame, so nothing it throws may escape.
function renderRisk() {
  const want = selectRiskWant(store.getState());
  if (!want.active) return;
  const view = riskController.view();
  if (view.reply) distributionLine ??= defaultRiskLine(view.reply);
  try {
    renderRiskPanel(
      riskPanel,
      {
        ...view,
        profiles: want.profiles,
        line: distributionLine ?? { mode: "amount", value: 1e4, style: "percent" },
        ...riskSize
      },
      riskHandlers
    );
  } catch (error) {
    console.error(error);
  }
}

new ResizeObserver(([entry]) => {
  const width = Math.round(entry.contentRect.width);
  const height = Math.round(entry.contentRect.height);
  if (width === riskSize.width && height === riskSize.height) return;
  riskSize = { width, height };
  scheduleRiskRender();
}).observe(riskPlotsHost(riskPanel));

// A drag frame of term `key`: the panel draws `dragged` against the term the store confirmed.
function previewDistribution(key, dragged) {
  const state = store.getState();
  const committed = state.remote.snapshot?.terms?.[key];
  if (!committed) return;
  if (distributionPanel.hidden || !distributionPayload || !distributionInView) return;
  if (!sameDistributionRequest(selectDistributionRequest(state), distributionPayloadRequest)) return;
  distributionPreview = previewEta(distributionPayload, key, committed, dragged);
  scheduleDistributionRender();
}

function endDistributionPreview(cleared) {
  if (!cleared || !distributionPreview) return;
  const request = selectDistributionRequest(store.getState());
  if (!sameDistributionRequest(request, distributionPayloadRequest)) return;
  distributionPreview = null;
  renderDistribution();
}

// The panel draws inside the chart's render and the store's notify loop, so
// nothing it throws may escape: it shows the panel's own message instead.
function renderDistribution() {
  if (distributionPanel.hidden || !distributionPayload || !distributionLine) return;
  const inputs = [
    distributionPayload,
    distributionLine,
    distributionPreview,
    distributionWidth,
    document.documentElement.getAttribute("data-theme")
  ];
  // The same inputs draw the same panel, whatever else made the workspace render.
  if (
    distributionShown && distributionDrawn &&
    inputs.every((input, i) => input === distributionDrawn[i])
  ) {
    return;
  }
  // Below the fold it waits until it is scrolled to. The first draw gives the column its height.
  if (distributionDrawn && !distributionInView) {
    distributionStale = true;
    return;
  }
  distributionDrawn = inputs;
  distributionShown = true;
  distributionStale = false;
  try {
    renderDistributionPanel(
      distributionPanel,
      distributionPayload,
      distributionLine,
      distributionHandlers,
      distributionPreview ?? "edited",
      distributionWidth
    );
  } catch (error) {
    console.error(error);
    renderDistributionMessage(distributionPanel, DISTRIBUTION_UNDRAWABLE);
  }
}

function renderChartOnly() {
  const state = store.getState();
  if (shownInteraction()) {
    drawInteraction(shownInteraction());
    return;
  }
  const term = currentTerm();
  if (!state.remote.snapshot || !term || state.view.termView === "table") return;
  const selection = state.view.preview && state.view.preview.term === selectedTerm()
    ? new Set(state.view.preview.selection)
    : currentSelection();
  drawChart(term, selection, chartContext);
}

// A splice groups its features by piece, then by parameter; another
// distributional model by family parameter.
function featureGroups(terms, splice, interactions = {}) {
  if (splice) return pieceGroups(terms, splice);
  return withInteractions(hasParameters(terms)
    ? parameterGroups(terms).map((group) => [group.label, group.terms, group.role])
    : groupedTerms(terms), interactions);
}

// Every row's mini curve follows every edit, so the key carries the chart generation.
// A splice's locked shape row changes only with the fit, which the revision keys.
function termCatalogueKey(terms, chartGeneration, splice, interactions) {
  const groups = featureGroups(terms, splice, interactions).map(
    ([group, names]) => `${group}\u0000${names.join("\u0000")}`
  ).join("\u0001");
  return `${groups}\u0002${chartGeneration ?? 0}`;
}

// The revision stands in for every row's EDF, which only a refit changes; a
// stage leaves the revision, so the waiting terms are keyed on their own.
function selectFeatureListRenderState(state) {
  const snapshot = selectSnapshot(state);
  return {
    ready: snapshot !== null,
    catalogueKey: snapshot
      ? termCatalogueKey(snapshot.terms || {}, snapshot.chart_generation, snapshot.splice, snapshot.interactions)
      : "",
    revision: selectModelRevision(state),
    activeTerm: selectActiveTermName(state),
    feature: state.view.feature,
    waiting: selectWaitingTerms(state).join("\u0000")
  };
}

function sameFeatureListRenderState(next, previous) {
  return next.ready === previous.ready &&
    next.catalogueKey === previous.catalogueKey &&
    next.revision === previous.revision &&
    next.activeTerm === previous.activeTerm &&
    next.feature === previous.feature &&
    next.waiting === previous.waiting;
}

function renderFeatureListState() {
  const state = store.getState();
  const snapshot = selectSnapshot(state);
  const terms = snapshot?.terms ?? {};
  const interactions = snapshot?.interactions ?? {};
  renderFeatureList(featureListNodes, {
    groups: featureGroups(terms, snapshot?.splice, interactions),
    terms,
    activeTerm: selectActiveTermName(state) || state.view.feature.name,
    interactions,
    query: featureQuery,
    open: featureListOpen,
    waiting: new Set(selectWaitingTerms(state))
  });
}

function selectChartRenderState(state) {
  const activeTerm = selectActiveTermName(state);
  const view = state.view;
  return {
    ready: state.remote.snapshot !== null,
    chartEpoch: state.remote.chartEpoch,
    activeTerm,
    feature: view.feature,
    mode: view.mode,
    termView: view.termView,
    showCi: view.showCi,
    showContrib: view.showContrib,
    freeLevels: view.freeLevels,
    showFreeLevels: view.showFreeLevels,
    showUnsmoothed: view.showUnsmoothed,
    unsmoothed: view.unsmoothed,
    groupMode: Object.prototype.hasOwnProperty.call(view.groupModeByTerm, activeTerm)
      ? view.groupModeByTerm[activeTerm]
      : null
  };
}

function sameChartRenderState(next, previous) {
  return next.ready === previous.ready &&
    next.chartEpoch === previous.chartEpoch &&
    next.activeTerm === previous.activeTerm &&
    next.feature === previous.feature &&
    next.mode === previous.mode &&
    next.termView === previous.termView &&
    next.showCi === previous.showCi &&
    next.showContrib === previous.showContrib &&
    next.freeLevels === previous.freeLevels &&
    next.showFreeLevels === previous.showFreeLevels &&
    next.showUnsmoothed === previous.showUnsmoothed &&
    next.unsmoothed === previous.unsmoothed &&
    next.groupMode === previous.groupMode;
}

function selectHistoryRenderState(state) {
  const timeline = state.remote.snapshot?.timeline || null;
  return { timeline, key: timeline ? JSON.stringify(timeline) : "" };
}

function sameHistoryRenderState(next, previous) {
  return next.key === previous.key;
}

function renderHistoryState({ timeline }) {
  if (timeline) renderHistory(timeline, historyFrame);
}

function selectAppBarRenderState(state) {
  const snapshot = state.remote.snapshot;
  return {
    ready: snapshot !== null,
    activeView: tabOf(state.view.activeView),
    undoLabel: snapshot?.undo_redo.undo ?? null,
    redoLabel: snapshot?.undo_redo.redo ?? null,
    canRevert: Boolean(snapshot && revertAvailable(snapshot)),
    busy: state.request.mutation.status === "running",
    // A blocking mutation is a fit, and so is a job: Refit, a structural step or a re-profile.
    refitting: state.request.mutation.status === "running" &&
      (state.request.mutation.blocking === true || state.request.mutation.job !== undefined),
    pendingCount: selectPendingSteps(state).length,
    refitReason: snapshot?.unavailable?.refit ?? null
  };
}

function sameAppBarRenderState(next, previous) {
  return next.ready === previous.ready &&
    next.activeView === previous.activeView &&
    next.undoLabel === previous.undoLabel &&
    next.redoLabel === previous.redoLabel &&
    next.canRevert === previous.canRevert &&
    next.busy === previous.busy &&
    next.refitting === previous.refitting &&
    next.pendingCount === previous.pendingCount &&
    next.refitReason === previous.refitReason;
}

function renderAppBarState(state) {
  if (!state.ready) return;
  renderAppBar({
    root: appBar,
    activeView: state.activeView,
    undoButton: undoAction,
    redoButton: redoAction,
    revertButton: revertAction,
    refreshButton: refreshAction,
    undoLabel: state.undoLabel,
    redoLabel: state.redoLabel,
    canRevert: state.canRevert,
    busy: state.busy,
    refitting: state.refitting,
    refitButton: refitPendingAction,
    refitCount: refitPendingCount,
    pendingCount: state.pendingCount,
    refitReason: state.refitReason
  });
}

function selectActiveViewRenderState(state) {
  return {
    ready: state.remote.snapshot !== null,
    activeView: state.view.activeView
  };
}

function sameActiveViewRenderState(next, previous) {
  return next.ready === previous.ready && next.activeView === previous.activeView;
}

function renderActiveViewState({ ready, activeView }) {
  if (!ready) return;
  renderAppView(activeView);
  renderPill();
  const evidence = openReportEvidence(store.getState());
  if (evidence) renderReportEvidence(evidence, activeView);
}

function renderSnapshotRevision(revision) {
  if (revision === null) return;
  svg.dataset.modelRevision = String(revision);
  summaryFrame.dataset.modelRevision = String(revision);
}

function selectionContextNote(term) {
  return activeGroupDisplayMode() === "collapsed" &&
    term.group_display &&
    term.group_display.available
    ? "original line is grouped by exposure-weighted averaging"
    : "";
}

function renderSelectionState({ termName, indices }) {
  if (termName !== selectedTerm()) return;
  const term = currentTerm();
  if (!term) return;
  const selection = new Set(indices);
  updateCollapseAction(term, selection);
  updateShapeActions(term, selection);
  updateRuleActions(term, selection);
  updateChartSelection(term, selection, chartContext);
  renderContextBar(
    {
      nameNode: termNameNode,
      kindNode: termKind,
      edfNode: termEdf,
      referenceNode: termReference,
      ruleNode: termRule,
      statusNode
    },
    {
      name: termName,
      term,
      selectionSize: selection.size,
      note: selectionContextNote(term),
      pendingCount: selectPendingSteps(store.getState()).length,
      range: selectionSpanRange(term, selection, chartContext)
    }
  );
  renderKnotStatusLine();
}

function selectSelectionState(state) {
  const termName = selectActiveTermName(state);
  const impact = selectSnapshot(state)?.terms[termName]?.impact || {};
  return {
    termName,
    indices: selectCurrentSelection(state),
    weightedMeanRelativity: impact.weighted_mean_relativity,
    selectedWeightShare: impact.selected_weight_share,
    // The anchor's marks and a Shift-click's range follow them as well.
    anchor: state.view.selectionAnchor,
    span: state.view.selectionSpan
  };
}

function sameSelectionState(next, previous) {
  if (
    next.termName !== previous.termName ||
    next.weightedMeanRelativity !== previous.weightedMeanRelativity ||
    next.selectedWeightShare !== previous.selectedWeightShare ||
    next.anchor !== previous.anchor ||
    next.span !== previous.span ||
    next.indices.length !== previous.indices.length
  ) {
    return false;
  }
  return next.indices.every((value, index) => value === previous.indices[index]);
}

function renderMutationBusy(mutation) {
  const active = mutation.status === "running" && mutation.blocking === true;
  setAppBusy(active, mutation.operation || "Working...", mutation.detail || "Starting...");
  // What waited for the change may be tried again.
  if (mutation.status !== "running" && statusNode.textContent === CHANGE_RUNNING) {
    knotGestures?.say(null);
    renderSelectionState(selectSelectionState(store.getState()));
  }
  renderJobPill(refitPill, refitPillState(mutation.job));
  if (mutation.job) void peer?.sawJob({ id: mutation.job.job_id, phase: "started" });
}

function renderInteractionPreview(preview) {
  if (!preview || preview.term !== selectedTerm()) return;
  drawChart(preview.payload, new Set(preview.selection), chartContext);
}

function renderInteractionState(current, previous) {
  if (current.preview) {
    renderInteractionPreview(current.preview);
    return;
  }
  // A confirmed remote commit is rendered by the remote subscription. When
  // only the private preview is cleared (cancel or failed request), repaint
  // from the unchanged authoritative snapshot.
  if (!previous.preview || current.snapshot !== previous.snapshot) return;
  const term = currentTerm();
  if (term) drawChart(term, currentSelection(), chartContext);
}

function sameInteractionState(next, previous) {
  return next.preview === previous.preview && next.snapshot === previous.snapshot;
}

function renderRecovery(recovery) {
  if (!appAlert || !appAlertMessage || !appAlertRetry || !appAlertDismiss) return;
  const visibleRecovery = recovery || (retryInProgress ? retryRecovery : null);
  if (!visibleRecovery) {
    appAlert.hidden = true;
    appAlertMessage.textContent = "";
    appAlertRetry.hidden = false;
    appAlertRetry.disabled = false;
    appAlertDismiss.disabled = false;
    return;
  }
  appAlertMessage.textContent = visibleRecovery.message;
  appAlertRetry.hidden = !visibleRecovery.retry;
  appAlertRetry.disabled = retryInProgress || !visibleRecovery.retry;
  appAlertDismiss.disabled = retryInProgress;
  appAlert.hidden = false;
}

async function retryFailedMutation() {
  if (retryInProgress) return;
  const recovery = store.getState().request.recovery;
  if (!recovery || !recovery.retry) return;
  retryRecovery = recovery;
  retryInProgress = true;
  renderRecovery(null);
  try {
    await actions.retryMutation();
  } finally {
    retryInProgress = false;
    retryRecovery = null;
    renderRecovery(store.getState().request.recovery);
  }
}

function renderMetricsEvidence(evidence) {
  const off = toolOff("metrics");
  if (off) {
    renderToolOff(off, metricGrid, metricFreshness, metricRetry, "metric-pending");
    return;
  }
  const busy = evidence.status === "updating";
  metricGrid.setAttribute("aria-busy", busy ? "true" : "false");
  metricGrid.dataset.freshness = evidence.status;
  renderMetricGrid(evidence.payload, { metricGrid, metricSelect });
  if ((evidence.status === "error" || evidence.status === "stale") && evidence.payload === null) {
    metricGrid.textContent = evidence.error || "Metric unavailable.";
  }
  renderEvidenceFreshness(evidence, {
    statusNode: metricFreshness,
    retryButton: metricRetry,
    loading: "Loading metrics...",
    updating: "Updating metrics...",
    stale: "Metrics may be stale.",
    error: "Metrics unavailable."
  });
}

// The evidence of the report on screen, or null on a view that is not a report.
function openReportEvidence(state) {
  const activeView = state.view.activeView;
  return isReportView(activeView) ? state.request.evidence[activeView] : null;
}

function renderReportEvidence(evidence, activeView) {
  const busy = evidence.status === "updating";
  reportFrame.setAttribute("aria-busy", busy ? "true" : "false");
  reportFrame.dataset.freshness = evidence.status;
  if (!isReportView(activeView)) return;
  const title = assessEntry(activeView)?.label ?? "";
  const payloadMatchesView = evidence.payload !== null && evidence.payload.report === activeView;
  if (payloadMatchesView) {
    renderReport(evidence.payload, { reportTitle, reportStatus, reportFrame, title }, cvTab, diagnoseTab);
  } else {
    reportTitle.textContent = title;
    reportFrame.innerHTML = "";
  }
  if (!payloadMatchesView && evidence.status !== "error" && evidence.status !== "stale") {
    reportStatus.textContent = "Loading report...";
  }
  renderEvidenceFreshness(evidence, {
    statusNode: reportFreshness,
    retryButton: reportRetry,
    loading: "Loading report...",
    updating: "Updating report...",
    stale: "Report may be stale.",
    error: "Report unavailable."
  });
  // Before this tab's first report arrives, "Loading report..." above says it once; "Updating"
  // belongs to a report on screen.
  if (reportFreshness && !payloadMatchesView && (evidence.status === "updating" || evidence.status === "idle")) {
    reportFreshness.textContent = "";
  }
}

function renderSummaryEvidence(evidence, previous = null) {
  const off = toolOff("summary");
  if (off) {
    renderToolOff(off, summaryFrame, summaryStatus, summaryRetry, "summary-empty");
    return;
  }
  const state = store.getState();
  const revision = state.remote.snapshot?.model_revision;
  const evidenceMatchesRevision = evidence.revision === revision;
  const retainedPayloadIsFromPriorRevision = evidence.status === "updating" &&
    previous !== null && previous.revision !== evidence.revision;
  // A splice's summary has no coefficient rows, so no level display to match.
  const payloadMatchesLevelDisplay = evidence.payload === null || isSpliceSummary(evidence.payload) ||
    (evidence.payload.level_display || "expanded") === selectSummaryLevelDisplay(state);
  const payload = evidenceMatchesRevision &&
    !retainedPayloadIsFromPriorRevision &&
    payloadMatchesLevelDisplay
    ? evidence.payload
    : null;
  const retainedPayloadIsFromOtherLevelDisplay = evidenceMatchesRevision &&
    !retainedPayloadIsFromPriorRevision &&
    evidence.status === "updating" &&
    evidence.payload !== null &&
    !payloadMatchesLevelDisplay;
  const effectiveEvidence = !evidenceMatchesRevision
    ? { ...evidence, status: "stale", error: null }
    : retainedPayloadIsFromOtherLevelDisplay
      ? { ...evidence, status: "updating", error: null }
      : evidence;
  summaryFrame.setAttribute(
    "aria-busy",
    effectiveEvidence.status === "updating" ? "true" : "false"
  );
  summaryFrame.dataset.freshness = effectiveEvidence.status;
  if (payload !== null && isSpliceSummary(payload)) {
    renderSpliceSummary(payload);
  } else if (payload !== null) {
    renderSummary(payload, summaryNodes());
  } else if (retainedPayloadIsFromOtherLevelDisplay) {
    summaryFrame.innerHTML = "";
    summaryStatus.textContent = "Updating summary...";
  } else if (spliceSummaryPayload !== null) {
    // The splice summary held on screen while its answer is out of date: its
    // share arrow is redrawn for the model now in force, never left saying "now".
    renderSpliceSummary(spliceSummaryPayload);
  } else if (
    summaryFrame.innerHTML.trim().length === 0 &&
    (effectiveEvidence.status === "error" || effectiveEvidence.status === "stale")
  ) {
    summaryStatus.textContent = effectiveEvidence.error || "Summary unavailable.";
  }
  const summaryLabel = summaryStatus.textContent || "Summary";
  renderEvidenceFreshness(effectiveEvidence, {
    statusNode: summaryStatus,
    retryButton: summaryRetry,
    loading: "Loading summary...",
    updating: `${summaryLabel} · Updating...`,
    stale: `${summaryLabel} · Summary may be stale.`,
    error: "Summary unavailable."
  });
}

let spliceSummaryShown = "";
let spliceSummaryPayload = null;

// A splice's Summary tab: its own view, with no coefficient table, header
// chips or tiles. Its search, filter and level display, which act on the
// table, are hidden for a splice by the pane's kind.
function renderSpliceSummary(payload) {
  summaryStatus.textContent = "Summary";
  summaryNote.textContent = "";
  summarySearchCount.textContent = "";
  summaryModelChips.innerHTML = "";
  summaryTiles.innerHTML = "";
  spliceSummaryPayload = payload;
  const markup = spliceSummaryMarkup(payload, selectThresholdShare(store.getState()));
  if (markup === spliceSummaryShown && summaryFrame.firstElementChild !== null) return;
  summaryFrame.innerHTML = markup;
  spliceSummaryShown = markup;
}

let thresholdCardShown = "";

// The splice's threshold card reads the snapshot's splice and the share in
// force from the summary evidence, which a splice's Editor view asks for.
function selectThresholdCardState(state) {
  return { splice: state.remote.snapshot?.splice ?? null, reading: selectThresholdShare(state) };
}

function sameThresholdCardState(next, previous) {
  return next.splice === previous.splice &&
    next.reading?.share === previous.reading?.share &&
    next.reading?.status === previous.reading?.status;
}

function renderThresholdCard({ splice, reading }) {
  thresholdCardNode.hidden = splice === null;
  const markup = splice === null ? "" : thresholdCardMarkup(thresholdCard(splice, reading));
  if (markup === thresholdCardShown) return;
  thresholdCardNode.innerHTML = markup;
  thresholdCardShown = markup;
}

function renderEvidenceFreshness(evidence, options) {
  const { statusNode, retryButton, loading, updating, stale, error } = options;
  const retryable = evidence.status === "stale" || evidence.status === "error";
  if (retryButton) retryButton.hidden = !retryable;
  if (!statusNode) return;
  statusNode.dataset.freshness = evidence.status;
  if (evidence.status === "idle" && evidence.payload === null) {
    statusNode.textContent = loading;
  } else if (evidence.status === "updating") {
    statusNode.textContent = updating;
  } else if (evidence.status === "stale") {
    statusNode.textContent = evidence.error || stale;
  } else if (evidence.status === "error") {
    statusNode.textContent = evidence.error || error;
  } else if (statusNode !== summaryStatus) {
    statusNode.textContent = "";
  }
}

function updateGroupDisplayControl(term) {
  if (!groupDisplayWrap || !groupDisplayMode) return;
  const available = Boolean(term && term.group_display && term.group_display.available);
  groupDisplayMode.disabled = !available;
  if (!available) {
    groupDisplayMode.value = "expanded";
    return;
  }
  groupDisplayMode.value = activeGroupDisplayMode();
}

function updateNewLevelsControl(term) {
  if (!newLevelsWrap || !(newLevelsMode instanceof HTMLSelectElement) || !term) return;
  renderNewLevelsControl({ wrap: newLevelsWrap, select: newLevelsMode }, term);
}

function updateCollapseAction(term, selection) {
  const type = term.term_type || term.kind || "";
  const isLevelTerm = type === "categorical" || type === "ordered categorical";
  if (collapseLevels) {
    collapseLevels.hidden = !(isLevelTerm && selection.size >= 2);
  }
  if (ungroupLevels) {
    ungroupLevels.hidden = !(isLevelTerm && selectionTouchesCollapsedGroup(term, selection));
  }
  if (setReference) {
    const label = isLevelTerm ? selectedLevelLabel(term, selection) : null;
    setReference.hidden = label === null || label === term.reference?.level;
  }
  const special = specialActions(term, isLevelTerm ? selectedLevels(term, selection) : []);
  renderSpecialAction(makeSpecial, special.make);
  renderSpecialAction(returnToCurve, special.back);
}

// Make special and Back on the curve show their state; a disabled one says
// why in its popover.
function renderSpecialAction(button, state) {
  if (!button) return;
  button.hidden = !state.visible;
  button.setAttribute("aria-disabled", String(!state.enabled));
  renderShapeReason(button, state.reason);
}

// The last free-level comparison fitted, while its term and the fit in force
// are the ones in view, shown or not.
function keptFreeLevels() {
  const state = store.getState();
  const free = state.view.freeLevels;
  return freeLevelsShown(free, selectedTerm(), state.remote.snapshot?.fit_token) ? free : null;
}

// The free-level comparison in view: the kept one, while Free levels is on.
function shownFreeLevels() {
  return store.getState().view.showFreeLevels ? keptFreeLevels() : null;
}

// Free levels refits the model with the term's levels free, as Refit does a
// structural change, and draws them until the term or the model changes.
// Turned off, the comparison is kept: on again for the same term and fit, it
// is drawn at once, with no fit.
async function toggleFreeLevels() {
  if (shownFreeLevels()) {
    actions.patchView({ showFreeLevels: false });
    return;
  }
  if (keptFreeLevels()) {
    actions.patchView({ showFreeLevels: true });
    return;
  }
  if (editorOccupied()) return;
  const term = selectedTerm();
  stopContributionBuild();
  // The fit holds the editor as a refit does, so no other change starts under its overlay,
  // and like any new action it takes the place of an old error's banner.
  const result = await actions.holdEditor(
    { name: "Fitting free levels", detail: `Refitting the model with ${term}'s levels free` },
    () => editorClient.freeLevels(term)
  );
  if (result.ok) {
    actions.patchView({ freeLevels: result.value, showFreeLevels: true });
    if (result.value.notice) actions.showNotice(result.value.notice);
  } else if (!result.skipped) {
    actions.showNotice(result.error.message);
  }
}

// The Unsmoothed line in view: the term's line for the fit in force, while
// the toggle is on.
function shownUnsmoothed() {
  const state = store.getState();
  if (!state.view.showUnsmoothed) return null;
  const fitToken = state.remote.snapshot?.fit_token;
  const entry = unsmoothedEntry(state.view.unsmoothed, selectedTerm(), fitToken);
  return entry?.status === "ready" ? entry.line : null;
}

function patchUnsmoothed(term, entry) {
  actions.patchView({ unsmoothed: withUnsmoothed(store.getState().view.unsmoothed, term, entry) });
}

// One fit per term and fit in force, asked for while the toggle is on. It
// runs without holding the editor, so nothing blocks: the toggle is busy, and
// a refusal shows Python's sentence for that fit as its hover text.
async function fetchUnsmoothed(term, fitToken) {
  patchUnsmoothed(term, { fit_token: fitToken, status: "running", line: null, reason: null });
  try {
    const line = await editorClient.unsmoothed(term);
    patchUnsmoothed(term, { fit_token: line.fit_token, status: "ready", line, reason: null });
  } catch (error) {
    const refused = error instanceof EditorAPIError && error.status === 400;
    patchUnsmoothed(term, {
      fit_token: fitToken,
      status: refused ? "refused" : "failed",
      line: null,
      reason: error instanceof Error ? error.message : String(error)
    });
  }
}

function selectUnsmoothedNeed(state) {
  const snapshot = state.remote.snapshot;
  const term = selectActiveTermName(state);
  const fitToken = snapshot?.fit_token;
  return {
    show: state.view.showUnsmoothed,
    term,
    fitToken,
    offered: Boolean(snapshot?.terms?.[term]?.unsmoothed),
    known: unsmoothedEntry(state.view.unsmoothed, term, fitToken) !== null
  };
}

function sameUnsmoothedNeed(next, previous) {
  return next.show === previous.show && next.term === previous.term &&
    next.fitToken === previous.fitToken && next.offered === previous.offered &&
    next.known === previous.known;
}

function requestUnsmoothed(need) {
  if (need.show && need.offered && !need.known && need.fitToken !== undefined) {
    void fetchUnsmoothed(need.term, need.fitToken);
  }
}

// The choice lasts the session, across terms. Turned on again, it retries a
// request that failed, though not a fit Python refused.
function toggleUnsmoothed() {
  if (!unsmoothedButton || unsmoothedButton.getAttribute("aria-disabled") === "true") return;
  const state = store.getState();
  const show = !state.view.showUnsmoothed;
  const term = selectedTerm();
  const entry = unsmoothedEntry(state.view.unsmoothed, term, state.remote.snapshot?.fit_token);
  const unsmoothed = { ...state.view.unsmoothed };
  if (show && entry?.status === "failed") delete unsmoothed[term];
  actions.patchView({ showUnsmoothed: show, unsmoothed });
}

function renderUnsmoothedToggle(snapshot) {
  if (!unsmoothedButton) return;
  const view = store.getState().view;
  const term = selectedTerm();
  const entry = unsmoothedEntry(view.unsmoothed, term, snapshot.fit_token);
  const toggle = unsmoothedToggle(view.showUnsmoothed, snapshot.terms?.[term], entry);
  unsmoothedButton.hidden = toggle.hidden;
  unsmoothedButton.setAttribute("aria-pressed", String(toggle.pressed));
  unsmoothedButton.setAttribute("aria-disabled", String(toggle.disabled));
  if (toggle.busy) unsmoothedButton.setAttribute("aria-busy", "true");
  else unsmoothedButton.removeAttribute("aria-busy");
  unsmoothedButton.dataset.popoverBody = toggle.body;
}

function renderFreeLevelsToggle(snapshot) {
  if (!freeLevelsToggle) return;
  const term = snapshot.terms?.[selectedTerm()];
  freeLevelsToggle.hidden = (term?.term_type || term?.kind) !== "ordered categorical";
  freeLevelsToggle.setAttribute("aria-pressed", String(shownFreeLevels() !== null));
}

// The four shape icons share one state per selection, except that the bands
// of an ordered term bound the degree they can carry. The join toggle shows
// with them, and the palette's refit row only when something is on it.
function updateShapeActions(term, selection) {
  let shapesVisible = false;
  for (const button of shapeButtons) {
    const degree = Number(button.dataset.shapeDegree);
    const { visible, enabled, reason } = shapeButtonState(term, selection, degree);
    button.hidden = !visible;
    button.setAttribute("aria-disabled", String(!enabled));
    renderShapeReason(button, reason);
    shapesVisible = shapesVisible || visible;
  }
  shapeJoin.hidden = !shapesVisible;
  renderShapeJoin(term);
  shapeJoinSeparator.hidden = !shapesVisible;
  const refitVisible = shapesVisible ||
    [collapseLevels, ungroupLevels, setReference, makeSpecial, returnToCurve]
      .some((button) => button && !button.hidden);
  selectionRefitBreak.hidden = !refitVisible;
  selectionRefitLabel.hidden = !refitVisible;
}

// The Rules row's icons for the selection and, with a rule or an end picked, the Rule row:
// Found and Pinned for an end, the picked cap's or step limit's numbers, and the term's Python.
function updateRuleActions(term, selection) {
  const subject = store.getState().view.subject;
  selectionMenu.dataset.subject = subject.kind;
  let shown = false;
  for (const button of ruleButtons) {
    const { visible, reason } = ruleIconState(term, selection, button.dataset.rule);
    button.hidden = !visible;
    button.setAttribute("aria-disabled", String(reason !== null));
    renderShapeReason(button, reason);
    shown ||= visible;
  }
  ruleRow.hidden = !shown;
  // With one point selected, the icons it can use join the Structure row.
  ruleRow.firstElementChild.hidden = selection.size < 2;
  // A separator shows between two groups that each show an icon.
  const showing = (node, step) => node?.tagName === "BUTTON" && (!node.hidden || showing(node[step], step));
  for (const separator of ruleRow.querySelectorAll(".selection-separator")) {
    separator.hidden = !showing(separator.previousElementSibling, "previousElementSibling") ||
      !showing(separator.nextElementSibling, "nextElementSibling");
  }
  ruleButtons.find((button) => button.dataset.rule === "reach")?.setAttribute("aria-checked", String(reaches(term)));
  const pick = pickOf(subject);
  const item = pick && term.rule_tools?.available ? declaredOf(term)[pick.list][pick.index] : null;
  if (!item) return;
  const place = pick.side !== null && typeof item[pick.side] === "object";
  const found = item.kind === "max_step" ? term.rule_tools.say.found : null;
  pickButtons.found.hidden = pickButtons.pinned.hidden = pick.side === null;
  pickButtons.found.setAttribute("aria-disabled", String(place || found !== null));
  renderShapeReason(pickButtons.found, found);
  pickButtons.pinned.setAttribute("aria-disabled", String(!place));
  const names = { cap: ["Floor", "Ceiling"], max_step: term.levels ? ["Up", "Down"] : ["Up", "Down", "Per"] }[item.kind] ?? [];
  const values = [...(item.bounds ?? []), item.per];
  ruleNumbers.forEach((label, i) => {
    label.hidden = i >= names.length;
    label.firstElementChild.textContent = names[i] ?? "";
    label.lastElementChild.value = values[i] ?? "";
  });
  rulePython.textContent = term.rule_tools.python;
}

// A disabled shape icon says why; its own popover text outranks the operation help.
function renderShapeReason(button, reason) {
  if (reason === null) {
    delete button.dataset.popoverTitle;
    delete button.dataset.popoverBody;
    return;
  }
  button.dataset.popoverTitle = button.getAttribute("aria-label");
  button.dataset.popoverBody = reason;
}

// The selected source levels by label, in axis order: what a staged change names.
function selectedLevels(term, selection) {
  const levels = Array.isArray(term.levels) ? term.levels : [];
  return [...selection]
    .sort((left, right) => left - right)
    .filter((index) => index >= 0 && index < levels.length)
    .map((index) => String(levels[index]));
}

// One displayed level: a single source level, or one whole collapsed group.
function selectedLevelLabel(term, selection) {
  if (selection.size === 1) {
    const [index] = selection;
    return term.levels?.[index] ?? null;
  }
  const groups = Array.isArray(term.level_groups) ? term.level_groups : [];
  const group = groups.find((candidate) =>
    candidate.indices.length === selection.size &&
    candidate.indices.every((index) => selection.has(Number(index)))
  );
  return group ? group.label : null;
}

function selectionTouchesCollapsedGroup(term, selection) {
  const groups = Array.isArray(term.level_groups) ? term.level_groups : [];
  if (!groups.length || !selection.size) return false;
  for (const group of groups) {
    const indices = Array.isArray(group.indices) ? group.indices : [];
    if (indices.some((index) => selection.has(Number(index)))) return true;
  }
  return false;
}

function updateResetOrderAction(term) {
  if (!resetOrder) return;
  const type = term.term_type || term.kind || "";
  resetOrder.hidden = !(type === "categorical" && term.level_order_changed);
}

function updateHandleCount(term) {
  const view = store.getState().view;
  const controls = term.controls;
  const active = visualMode() === "handles" && controls && controls.count;
  handleCountWrap.hidden = !active;
  const canShowContrib = active && showsRelativity(term) &&
    Array.isArray(controls.basis) && controls.basis.length > 0;
  basisToggle.hidden = !canShowContrib;
  contribPlay.hidden = !canShowContrib;
  contribTools.hidden = !canShowContrib;
  contribPlay.disabled = buildFrame !== null;
  basisToggle.setAttribute("aria-pressed", String(Boolean(view.showContrib && canShowContrib)));
  if (!canShowContrib) {
    stopContributionBuild();
    if (view.showContrib) {
      actions.patchView({ showContrib: false });
      return true;
    }
  }
  if (!active) return false;
  const min = Math.max(3, Number(controls.min_count || 3));
  const max = Math.max(min, Number(controls.max_count || controls.count || min));
  const value = Math.min(max, Math.max(min, Number(controls.count || min)));
  handleCount.min = String(min);
  handleCount.max = String(max);
  handleCount.value = String(value);
  handleCountValue.textContent = String(value);
  return false;
}

function applyTermDefaults(term) {
  const view = store.getState().view;
  const patch = {};
  // A grouped term opens as Settings' "Groups shown as" says.
  if (
    term.group_display &&
    term.group_display.available &&
    !view.groupModeByTerm[selectedTerm()]
  ) {
    patch.groupModeByTerm = {
      ...view.groupModeByTerm,
      [selectedTerm()]: loadSettings().groupsDefault
    };
  }
  // A term whose knots cannot change, or a display that hides them, leaves Knots for Select.
  if (view.mode === "knots" && !offeredKnotTool(term).available) {
    patch.mode = "select";
  }
  if (!term.controls) {
    if (view.mode === "handles") patch.mode = "select";
    if (view.showContrib) patch.showContrib = false;
  } else if (!canShowContributions(term) && view.showContrib) {
    patch.showContrib = false;
  }
  if (!Object.keys(patch).length) return false;
  actions.patchView(patch);
  return true;
}

function buildDurationMs() {
  return loadSettings().buildDurationMs;
}

function startContributionBuild() {
  const term = currentTerm();
  if (!canShowContributions(term)) return;
  stopContributionBuild();
  buildProgress = 0;
  actions.patchView({ mode: "handles", showContrib: true });
  runContributionBuild(0);
}

function runContributionBuild(fromProgress) {
  const initialProgress = Math.max(0, Math.min(1, Number(fromProgress) || 0));
  const duration = Math.max(1, buildDurationMs() * (1 - initialProgress));
  const started = performance.now();
  const step = (now) => {
    const elapsed = Math.max((now - started) / duration, 0);
    const progress = Math.min(initialProgress + elapsed * (1 - initialProgress), 1);
    buildProgress = progress;
    if (progress >= 1) {
      buildFrame = null;
      contribPlay.disabled = false;
    }
    renderChartOnly();
    if (progress < 1) {
      buildFrame = requestAnimationFrame(step);
    }
  };
  buildProgress = initialProgress;
  buildFrame = requestAnimationFrame(step);
  contribPlay.disabled = true;
  renderChartOnly();
}

function advanceContributionBuild() {
  const term = currentTerm();
  if (buildFrame === null || !canShowContributions(term)) return false;
  const controls = term.controls || {};
  const basis = Array.isArray(controls.build_basis) && controls.build_basis.length
    ? controls.build_basis
    : controls.basis;
  const count = Array.isArray(basis) ? basis.length : 0;
  if (!count) return false;
  const current = Math.max(0, Math.min(1, Number(buildProgress) || 0));
  const next = Math.min(1, (Math.floor(current * count) + 1) / count);
  cancelAnimationFrame(buildFrame);
  buildFrame = null;
  buildProgress = next;
  if (next < 1) {
    runContributionBuild(next);
  } else {
    contribPlay.disabled = false;
    renderChartOnly();
  }
  return true;
}

function stopContributionBuild() {
  if (buildFrame !== null) {
    cancelAnimationFrame(buildFrame);
    buildFrame = null;
  }
  buildProgress = null;
  contribPlay.disabled = false;
}

svg.addEventListener(
  "pointerdown",
  (event) => {
    if (event.button !== 0) return;
    if (!advanceContributionBuild()) return;
    event.preventDefault();
    event.stopImmediatePropagation();
  },
  true
);

// The wheel works on the chart pressed or focused last, and scrolls the page otherwise. Each
// chart's Home button belongs to it.
const chartFocus = bindChartFocus(document);
chartFocus.register(svg, [resetZoom]);
chartFocus.register(checkFrame, [checkHome]);

let saidBefore = null;
const interactions = bindInteractions({
  svg,
  mode: interactionMode,
  wheelActive: () => chartFocus.isActive(svg),
  changeHeld: editorOccupied,
  selectedTerm,
  currentTerm,
  currentSelection,
  selectionAnchor,
  setSelectionAnchor,
  setSelectionSpan,
  setPreviewTerm: setInteractionPreview,
  clearPreviewTerm: clearInteractionPreview,
  onDragFrame: previewDistribution,
  redrawChart: renderChartOnly,
  setZoom,
  clearZoom,
  feature: () => store.getState().view.feature,
  zoomKey: () => zoomKey(store.getState().view.feature),
  actions,
  stageRules: stageRuleChange,
  drawRuleDrag: (frame, moved) => drawRuleLayers(svg, frame, moved),
  // The status line says why a dragged end stopped, and what it said before once it moves on.
  say: (sentence) => {
    saidBefore ??= statusNode.textContent;
    statusNode.textContent = sentence ?? saidBefore;
    if (sentence === null) saidBefore = null;
  },
});
// Escape stops a drag of a rule's end before any other key handler sees it.
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && interactions.cancelDrag()) event.stopImmediatePropagation();
}, true);
knotGestures = bindKnotGestures({
  svg,
  active: () => knotsModeOn(),
  onChange: stageKnotChange,
  onStatus: renderKnotStatusLine,
  redraw: (ui) => {
    drawKnotLayer(svg, svg._knotFrame ?? null, ui);
    drawKnotBasis(svg, svg._knotFrame ?? null, ui);
  }
});
bindKnotBar(knotBarNodes, {
  term: currentTerm,
  onChange: stageKnotChange,
  onBasis: stageBasisChange,
  onRefuse: (message) => knotGestures.say(message),
  onSettled: () => {
    const term = currentTerm();
    if (term) renderKnotBar(knotBarNodes, term, knotsModeOn(term));
  }
});
bindPointLens(svg, shownInteraction);
bindPointTooltip(svg, shownInteraction);
// The anchor's tags step aside while the pointer drags on the chart.
bindDragWatch(svg, document.querySelector(".chart-shell"), CLICK_SLOP);

function selectFeature(term) {
  if (term !== selectedTerm()) actions.setActiveTerm(term);
}

// Showing an interaction is the page's own view: Python is told nothing, and the palette, which
// acts on a term, lets go of what it held.
function showInteraction(name) {
  store.update((state) => withSubject(showFeature(state, { kind: "interaction", name }), { type: "clear" }));
}

bindFeatureList(featureListNodes, {
  onSelect: selectFeature,
  onInteraction: showInteraction,
  onQuery: (query) => {
    featureQuery = query;
    renderFeatureListState();
  },
  onToggle: () => {
    featureListOpen = !featureListOpen;
    storeFeatureListOpen(featureListOpen);
    renderFeatureListState();
  }
});
renderFeatureListState();

// The Assess list, and its tab stop, have one owner.
// Its Add a graph row opens the overview with the choice open, and focus in it.
const assessList = bindAssessList(assessRows, {
  onOpen: showView,
  onAdd: async () => {
    await showView("assess");
    if (store.getState().view.picker.state === "closed") store.update((state) => withPicker(state, { type: "open" }));
    focusGraphPicker(graphPicker);
  }
});
// Open in new window shows the open Assess view in one second window; a click
// again moves that window to the view now open. A notebook cell cannot offer
// it, and the second window does not offer it again.
for (const button of document.querySelectorAll("[data-assess-window]")) {
  button.hidden = notebookHost || assessWindow;
  button.addEventListener("click", () => {
    const view = store.getState().view.activeView;
    window.open(
      assessWindowUrl(window.location.href, tabOf(view) === "assess" ? view : "assess"),
      `superglm-assess-${window.location.port}`,
      "popup,width=1280,height=860"
    );
  });
}
// A card opens its report, and focus goes to the report's entry in the list. A graph's ×
// removes it, and "+" opens the choice of graphs below the cards, or closes it.
bindOverview(assessCards, {
  onOpen: (id) => {
    void showView(id);
    assessRows.querySelector(`[data-assess-entry="${id}"]`)?.focus();
  },
  onRemove: (id) => {
    if (!canChangeGraphs) return;
    store.update((state) => withGraphChoice(state, { type: "remove", key: id }));
    focusPlusCard();
  },
  onPlus: () => {
    const open = store.getState().view.picker.state !== "closed";
    store.update((state) => withPicker(state, { type: open ? "close" : "open" }));
    if (!open) focusGraphPicker(graphPicker);
  }
});
// Focus on "+", or on the overview's entry in the list where no graph can be added.
function focusPlusCard() {
  const plus = assessCards.querySelector("[data-plus]");
  const target = plus ?? assessRows.querySelector('[data-assess-entry="assess"]');
  target?.focus();
}
// The choice of graphs: its clicks and keys move the panel, an Add adds the graph and leaves the
// choice open, and closing it gives focus back to "+".
bindGraphPicker(graphPicker, {
  onEvent: (event) => {
    const kind = event.kind ?? store.getState().view.picker.kind;
    // An Add takes only inputs the model has now, and an input picked with Shift or Ctrl/Cmd
    // reads their order.
    store.update((state) => withPicker(state, event.type === "add" || event.type === "set"
      ? { ...event, among: selectCheckInputs(state).map((input) => input.name) } : event));
    if (event.type === "close") focusPlusCard();
    else if (event.type === "pick") focusGraphPicker(graphPicker);
    else if (!graphPicker.contains(document.activeElement)) {
      // Back, or an Add that took the inputs away: focus goes to the graph's own row.
      const rows = Array.from(graphPicker.querySelectorAll("[data-pick-kind]"));
      (rows.find((node) => node instanceof HTMLElement && node.dataset.pickKind === kind) ?? rows[0])?.focus();
    }
  },
  onRestore: () => store.update((state) => withGraphChoice(state, { type: "restore" }))
});
// A press outside the open choice, other than on what opens it, closes it, and leaves focus where
// the press put it.
document.addEventListener("pointerdown", (event) => {
  if (store.getState().view.picker.state === "closed") return;
  const target = event.target instanceof Element ? event.target : null;
  if (!target || graphPicker.contains(target) || target.closest("[data-plus]") || target.closest('[data-assess-entry="add-graph"]')) return;
  store.update((state) => withPicker(state, { type: "close" }));
}, true);
// An added graph's header selects point it at other inputs, in its place in the list; Remove
// takes the graph on screen out of Assess and goes back to the overview.
bindGraphInputs(checkInputs, (selected) => {
  const key = store.getState().view.activeView;
  const graph = isAddedGraphKey(key) ? parseGraphKey(key) : null;
  if (!graph) return;
  // The selects are disabled where the graphs cannot change; one moved anyway is set back.
  if (!canChangeGraphs) {
    renderCheckPanel();
    return;
  }
  const inputs = retargetedInputs(graph.inputs, selected);
  const before = store.getState().view.graphChoice;
  // The retarget moves the view with the graph (state/graph_choice.js); showView asks for it.
  store.update((state) => withGraphChoice(state, { type: "retarget", key, inputs }));
  if (store.getState().view.graphChoice !== before) void showView(graphKey(graph.kind, inputs));
  else renderCheckPanel();
});
// A threshold typed, or a split chosen, points the graph on screen at it in its place, as the
// input selects do; the Mode and the level only change what Edit against fit draws, in any window.
bindMeanControls(checkMeanControls, (event) => {
  // Calibration by threshold's reading only changes how its plot is drawn, in any window.
  if (event.type === "reading") {
    actions.patchView({ thresholdReading: event.reading });
    return;
  }
  if (event.type === "mode" || event.type === "level") {
    store.update((state) => withCompareView(state, event.type === "level" ? event : { type: event.mode }));
    // By threshold draws a body asked when chosen; one the page holds for this model sends nothing.
    askOpenView();
    return;
  }
  const key = store.getState().view.activeView;
  const graph = isAddedGraphKey(key) ? parseGraphKey(key) : null;
  const threshold = event.type === "threshold" ? canonicalThreshold(event.text) : null;
  const inputs = event.type === "threshold" ? (threshold === null ? null : [threshold]) : (event.column ? [event.column] : []);
  // Text that is no number, or a control moved where the graphs cannot change, is set back.
  if (!graph || inputs === null || !canChangeGraphs) {
    restoreMeanControls(checkMeanControls);
    renderCheckPanel();
    return;
  }
  const before = store.getState().view.graphChoice;
  store.update((state) => withGraphChoice(state, { type: "retarget", key, inputs }));
  if (store.getState().view.graphChoice !== before) {
    void showView(graphKey(graph.kind, inputs));
    return;
  }
  // A threshold or split the choice refuses (another graph holds it) is set back too.
  restoreMeanControls(checkMeanControls);
  renderCheckPanel();
});
checkRemove.addEventListener("click", () => {
  const key = store.getState().view.activeView;
  if (!isGraphView(key) || !canChangeGraphs) return;
  store.update((state) => withGraphChoice(state, { type: "remove", key }));
  void showView("assess");
  assessRows.querySelector('[data-assess-entry="assess"]')?.focus();
});
// Compare with the fit draws the fitted model beside the edit; it asks Python for nothing.
// The large view's switch is the same one view flag.
for (const button of [overviewCompare, checkCompare]) {
  button.addEventListener("click", () => {
    if (button.getAttribute("aria-disabled") === "true") return;
    actions.patchView({ compareOriginal: !store.getState().view.compareOriginal });
  });
}
// Highlight colours what left a band or passed a luck line; it asks Python for nothing, and the
// flags and counts stay as they are. The large view's switch is the same one view flag.
for (const button of [overviewHighlight, checkHighlight]) {
  button.addEventListener("click", () => {
    actions.patchView({ highlightOutside: !store.getState().view.highlightOutside });
  });
}
// A check's viewport is the page's alone: it is kept per check for the session, and nothing
// asks Python. This is its one setter, for a zoom or pan, Home, and the rows under a check
// replaced.
function moveCheckViewport(report, event) {
  const { view } = store.getState();
  const next = moveViewport(view.checkViewport, report, event);
  if (next !== view.checkViewport) actions.patchView({ checkViewport: next });
}
// The open check's gestures zoom it on the rows its plot is drawn from, and Home shows it whole.
function setCheckZoom(domain) {
  const report = store.getState().view.activeView;
  if (!isCheckReport(report)) return;
  if (domain === null) {
    moveCheckViewport(report, { type: "home" });
    return;
  }
  const drawing = checkDrawing.current();
  if (!plotted(drawing) || drawing.report !== report) return;
  moveCheckViewport(report, { type: "zoom", split: splitOf(drawing.payload), domain });
}
// The open check as drawn, with its hover readout, zoom and pan.
const checkDrawing = bindCheckDrawing(checkNodes, { focus: chartFocus, onZoom: setCheckZoom });
// Home shows the check whole, and drops a gesture still waiting for its frame.
checkHome.addEventListener("click", () => checkDrawing.reset());
// A new size redraws the open check at it, from the evidence the page holds.
new ResizeObserver(() => {
  const { width, height } = checkFrameSize();
  if (`${width}x${height}` !== checkDrawing.size()) renderCheckPanel();
}).observe(checkFrame);
assessList.render(store.getState().view.activeView, assessListChecks(store.getState()));
renderOverview();

bindSummarySearch(summarySearch, (query) => {
  summaryQuery = query;
  summaryToggled.clear();
  applySummaryView(summaryNodes());
});
bindSummaryFilter(summaryFilterNode, (filter) => {
  summaryFilter = filter;
  renderSummaryFilter(summaryFilterNode, filter);
  applySummaryView(summaryNodes());
});
bindSummarySections(summaryFrame, (term, open) => {
  summaryToggled.set(term, !open);
  applySummaryView(summaryNodes());
});

// New levels → is a session operation on the in-force model: no refit, and
// one entry on the one Undo history.
if (newLevelsMode instanceof HTMLSelectElement) {
  newLevelsMode.addEventListener("change", async () => {
    await executeStateMutation("/set_unseen", {
      term: selectedTerm(),
      unseen: newLevelsMode.value
    });
    // A refused choice leaves the policy in force, which the select shows again.
    updateNewLevelsControl(currentTerm());
  });
}

if (groupDisplayMode) {
  groupDisplayMode.addEventListener("change", () => {
    const view = store.getState().view;
    const term = selectedTerm();
    const zoomByTerm = { ...view.zoomByTerm };
    delete zoomByTerm[term];
    actions.patchView({
      groupModeByTerm: { ...view.groupModeByTerm, [term]: groupDisplayMode.value },
      zoomByTerm
    });
  });
}

for (const input of summaryLevelDisplayInputs) {
  input.addEventListener("change", () => {
    if (!input.checked) return;
    actions.patchView({ summaryLevelDisplay: input.value });
    if (toolOff("summary")) return;
    actions.schedulePanelEvidence(
      "summary",
      "/summary",
      summaryRequestPayload(),
      { immediate: true }
    );
  });
}

basisToggle.addEventListener("click", () => {
  stopContributionBuild();
  actions.patchView({ showContrib: !store.getState().view.showContrib });
});

contribPlay.addEventListener("click", startContributionBuild);

bindTermViewToggle(termViewToggle, {
  onChange: (termView) => {
    if (termView === "table" && toolOff("rating_table")) return;
    actions.patchView({ termView });
  }
});

handleCount.addEventListener("input", () => {
  handleCountValue.textContent = handleCount.value;
});

handleCount.addEventListener("change", async () => {
  await executeStateMutation("/control_count", {
    term: selectedTerm(),
    count: Number(handleCount.value)
  });
  updateHandleCount(currentTerm());  // a refused count is taken back
});

for (const button of document.querySelectorAll("button[data-op]")) {
  button.addEventListener("click", async () => {
    const operation = button.dataset.op;
    if (operation === "select_all") {
      const term = currentTerm();
      if (!term) return;
      actions.setSelection(selectedTerm(), term.x.map((_, index) => index));
      return;
    }
    stopContributionBuild();
    // Each operation names the term this page shows: Python's selected term
    // is shared, and another page of the same session may have moved it.
    const term = selectedTerm();
    await executeStateMutation("/op", term ? { operation, term } : { operation });
  });
}

ciToggle.addEventListener("click", () => {
  actions.patchView({ showCi: !store.getState().view.showCi });
});

resetZoom.addEventListener("click", interactions.resetZoomView);
if (appAlertRetry) {
  appAlertRetry.addEventListener("click", () => {
    void retryFailedMutation();
  });
}
if (appAlertDismiss) {
  appAlertDismiss.addEventListener("click", () => actions.dismissRecovery());
}
if (metricRetry) {
  metricRetry.addEventListener("click", () => { void actions.retryEvidence("metrics"); });
}
if (summaryRetry) {
  summaryRetry.addEventListener("click", () => { void actions.retryEvidence("summary"); });
}
if (reportRetry) {
  reportRetry.addEventListener("click", () => {
    const activeView = store.getState().view.activeView;
    if (isReportView(activeView)) void actions.retryEvidence(activeView);
  });
}
checkRetry.addEventListener("click", () => {
  const state = store.getState();
  const activeView = state.view.activeView;
  if (isGraphView(activeView)) void actions.retryEvidence(drawnKey(state, activeView));
});
// Update asks again a body asked on open that an edit left from before it; it changes no
// graph, so it works in every window.
checkUpdate.addEventListener("click", askOpenView);
summarySource.addEventListener("change", refreshSummaryView);
refitOffset.addEventListener("click", async () => {
  if (editorOccupied()) return;
  stopContributionBuild();
  let snapshot = null;
  const result = await actions.holdEditor(
    {
      name: "Refitting fixed offsets",
      detail: "Refitting unedited terms around the edited offset"
    },
    async () => {
      const payload = await runOffsetRefit(summaryNodes(), refreshMetricsView);
      if (payload) snapshot = await actions.initialize();
      return payload;
    }
  );
  if (result.ok && result.value) {
    if (snapshot?.notice) actions.showNotice(snapshot.notice);
    refreshVisibleReports();
  } else if (!result.ok && !result.skipped) {
    actions.showNotice(result.error.message);
  }
});
if (reprofileTweedie) {
  reprofileTweedie.addEventListener("click", () => {
    if (editorOccupied()) return;
    stopContributionBuild();
    summarySource.value = "selected";
    showDistributionProfileDialog(summaryNodes(), "tweedie_p");
  });
}
if (reprofileNb2) {
  reprofileNb2.addEventListener("click", () => {
    if (editorOccupied()) return;
    stopContributionBuild();
    summarySource.value = "selected";
    showDistributionProfileDialog(summaryNodes(), "nb2_theta");
  });
}
if (profileRun) {
  profileRun.addEventListener("click", runProfileFromDialog);
}
if (collapseLevels) {
  collapseLevels.addEventListener("click", async () => {
    const term = currentTerm();
    if (!term) return;
    await runStructuralChange(stageCollapse(selectedTerm(), selectedLevels(term, currentSelection())));
  });
}
if (ungroupLevels) {
  ungroupLevels.addEventListener("click", async () => {
    const term = currentTerm();
    if (!term) return;
    await runStructuralChange(stageUngroup(selectedTerm(), selectedLevels(term, currentSelection())));
  });
}
if (setReference) {
  setReference.addEventListener("click", async () => {
    const term = currentTerm();
    const label = term ? selectedLevelLabel(term, currentSelection()) : null;
    if (label === null) return;
    await runStructuralChange(stageReference(selectedTerm(), label));
  });
}
for (const [button, stage] of [[makeSpecial, stageSpecial], [returnToCurve, stageOnCurve]]) {
  if (!button) continue;
  button.addEventListener("click", async () => {
    const term = currentTerm();
    if (!term || button.getAttribute("aria-disabled") === "true") return;
    await runStructuralChange(stage(selectedTerm(), selectedLevels(term, currentSelection())));
  });
}
if (freeLevelsToggle) freeLevelsToggle.addEventListener("click", toggleFreeLevels);
if (unsmoothedButton) unsmoothedButton.addEventListener("click", toggleUnsmoothed);
for (const button of shapeButtons) {
  button.addEventListener("click", async () => {
    const term = currentTerm();
    const range = term && shapeRangeForSelection(term, currentSelection());
    if (!range || button.getAttribute("aria-disabled") === "true") return;
    const degree = Number(button.dataset.shapeDegree);
    await runStructuralChange(
      stageShapeRange(
        selectedTerm(), range.lo, range.hi, degree,
        effectiveShapeJoin(shapeJoinChoice, term.shape.joins)
      )
    );
  });
}


// Each Rules gesture stages the term's whole declaration with one item changed.
function stageRuleChange(declared) {
  return runStructuralChange(stageRules(selectedTerm(), declared));
}
const offered = (button) => currentTerm() && button.getAttribute("aria-disabled") !== "true";
for (const button of ruleButtons) {
  button.addEventListener("click", () => {
    if (!offered(button)) return;
    const term = currentTerm();
    const kind = button.dataset.rule;
    void stageRuleChange(kind === "reach" ? withReach(term, !reaches(term)) : ruleChange(term, currentSelection(), kind));
  });
}
const picked = () => pickOf(store.getState().view.subject);
for (const button of [pickButtons.found, pickButtons.pinned]) {
  button.addEventListener("click", () => offered(button) && stageRuleChange(foundOrPinned(currentTerm(), picked())));
}
pickButtons.off.addEventListener("click", () => picked() && stageRuleChange(withoutPick(currentTerm(), picked())));
pickButtons.copy.addEventListener("click", () => void copyPython());
for (const label of ruleNumbers) {
  label.lastElementChild.addEventListener("change", () => {
    const numbers = ruleNumbers.filter((each) => !each.hidden).map(({ lastElementChild: box }) => (box.value === "" ? null : Number(box.value)));
    const per = numbers.length > 2 ? numbers.pop() : undefined;
    void stageRuleChange(withNumbers(currentTerm(), picked(), numbers, per));
  });
}
// The Python on the clipboard, or, where the page may not copy, selected in the palette to copy.
async function copyPython() {
  const tools = currentTerm()?.rule_tools;
  if (!tools?.available) return;
  const copied = await copyText(tools.python);
  statusNode.textContent = copied ? `Copied the Python for ${selectedTerm()}.` : tools.say.copy;
  if (!copied) window.getSelection()?.selectAllChildren(rulePython);
}
// With a rule picked in the palette, Escape clears the pick, Delete takes it off and Ctrl or Cmd+C
// copies the Python.
document.addEventListener("keydown", (event) => {
  const target = event.target;
  if (!picked() || selectionMenu.hidden || target.closest?.("input, textarea, select, [contenteditable]") || document.querySelector("dialog[open]")) return;
  const copy = (event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "c" && !String(window.getSelection());
  if (event.key === "Escape") actions.moveSubject({ type: "clear" });
  else if (event.key === "Delete" || event.key === "Backspace") pickButtons.off.click();
  else if (copy) void copyPython();
  else return;
  event.preventDefault();
});
// A pick made or cleared redraws the chart; a point selection redraws none.
store.subscribe((state) => state.view.subject, (subject, was) => {
  const term = currentTerm();
  if (term) updateRuleActions(term, currentSelection());
  if (pickOf(subject) || pickOf(was)) renderChartOnly();
});

jobPill?.addEventListener("click", () => {
  void showView(jobPill.dataset.view || "cv");
});
store.subscribe(
  (state) => state.remote.snapshot?.jobs_running ?? [],
  (jobs) => {
    for (const job of jobs) job.kind === "refit" ? followRefit(job) : cvTab.watch(job);
  },
  (left, right) => left.map((job) => job.job_id).join() === right.map((job) => job.job_id).join()
);
store.subscribe(selectChartRenderState, () => renderChartWorkspace(), sameChartRenderState);
// A gesture, and the preview it drew, belong to the view it began on.
store.subscribe((state) => state.view.feature, () => interactions.cancel());
// A zoom moves nothing outside the plot.
store.subscribe((state) => state.view.zoomByTerm[zoomKey(state.view.feature)] || null, renderChartOnly);
store.subscribe(selectUnsmoothedNeed, requestUnsmoothed, sameUnsmoothedNeed);
store.subscribe(selectRatingTableRequest, refreshRatingTable, sameRatingTableRequest);
store.subscribe(selectDistributionRequest, refreshDistribution, sameDistributionRequest);
store.subscribe(
  selectRiskWant,
  (want) => {
    riskController.sync(want);
    scheduleRiskRender();
  },
  sameRiskWant
);
// The Explain tab is offered to a SuperLSS session alone; another session shown it goes back.
store.subscribe(
  (state) => isLssSession(state.remote.snapshot),
  (lss) => {
    explainTab.hidden = !lss || assessWindow;
    if (!lss && store.getState().view.activeView === "risk") void showView("editor");
  }
);
store.subscribe((state) => state.view.preview === null, endDistributionPreview);
store.subscribe(
  selectFeatureListRenderState,
  renderFeatureListState,
  sameFeatureListRenderState
);
store.subscribe(selectThresholdCardState, renderThresholdCard, sameThresholdCardState);
// A session that offers no change that refits hides every control that makes one.
store.subscribe(selectStructuralOff, (structural) => renderStructuralOff(document.documentElement, structural));
renderStructuralOff(document.documentElement, selectStructuralOff(store.getState()));
renderThresholdCard(selectThresholdCardState(store.getState()));
function renderSummaryKind(splice) {
  if (!summaryPane) return;
  if (splice) summaryPane.dataset.kind = "splice";
  else delete summaryPane.dataset.kind;
}
store.subscribe((state) => state.remote.snapshot?.splice !== undefined, renderSummaryKind);
renderSummaryKind(store.getState().remote.snapshot?.splice !== undefined);
store.subscribe(
  (state) => JSON.stringify(state.remote.snapshot?.unavailable ?? {}),
  (unavailable) => renderSessionAvailability(JSON.parse(unavailable))
);
store.subscribe(selectHistoryRenderState, renderHistoryState, sameHistoryRenderState);
store.subscribe(selectAppBarRenderState, renderAppBarState, sameAppBarRenderState);
store.subscribe(
  selectActiveViewRenderState,
  renderActiveViewState,
  sameActiveViewRenderState
);
store.subscribe(
  (state) => state.remote.snapshot?.model_revision ?? null,
  renderSnapshotRevision
);
store.subscribe(
  (state) => state.remote.summary,
  (summary) => {
    if (summary) {
      summarySource.value = "selected";
    }
    renderSummaryEvidence(store.getState().request.evidence.summary);
  }
);
store.subscribe(selectSummaryLevelDisplay, (levelDisplay) => {
  for (const input of summaryLevelDisplayInputs) {
    input.checked = input.value === levelDisplay;
  }
  renderSummaryEvidence(store.getState().request.evidence.summary);
});
store.subscribe(
  (state) => state.request.evidence.summary,
  (evidence, previous) => {
    renderSummaryEvidence(evidence, previous);
    evidenceTiming.observe("summary", evidence, previous);
  }
);
store.subscribe(
  (state) => ({ preview: state.view.preview, snapshot: state.remote.snapshot }),
  renderInteractionState,
  sameInteractionState,
);
store.subscribe(selectSelectionState, renderSelectionState, sameSelectionState);
store.subscribe(selectActiveTermName, () => {
  summaryToggled.clear();
  applySummaryView(summaryNodes(), { follow: true });
});
store.subscribe(selectSummaryMarks, () => applySummaryView(summaryNodes()));
store.subscribe((state) => state.request.recovery, renderRecovery);
store.subscribe((state) => state.request.mutation, renderMutationBusy);
store.subscribe(
  (state) => state.request.evidence.metrics,
  (evidence, previous) => {
    renderMetricsEvidence(evidence);
    evidenceTiming.observe("metrics", evidence, previous);
  }
);
// A change of view draws its report in renderActiveViewState; this draws the open
// report's evidence as it moves.
store.subscribe(
  (state) => ({ activeView: state.view.activeView, evidence: openReportEvidence(state) }),
  ({ activeView, evidence }, previous) => {
    if (evidence && activeView === previous.activeView) renderReportEvidence(evidence, activeView);
  },
  (next, previous) => next.evidence === previous.evidence
);
// The cards redraw when the evidence of a report or offered check they read moves, the offer
// changes, Compare with the fit or Highlight outside the band is turned, or the model in force
// comes to differ from the fit or stops differing.
store.subscribe(
  (state) => [
    state.view.compareOriginal,
    state.view.highlightOutside,
    differsFromFit(state.remote.snapshot),
    selectOfferedChecks(state).join(),
    state.view.graphChoice,
    state.view.picker,
    selectOfferedGraphs(state),
    selectCheckInputs(state),
    ...overviewReports(selectShownGraphs(state)).map((name) => evidenceAt(state, name))
  ],
  renderOverview,
  (next, previous) => next.length === previous.length && next.every((item, index) => item === previous[index])
);
// The open check is drawn when the page becomes ready or the view changes, and redrawn when its
// evidence moves, the offer changes, a switch is turned, or the model in force comes to differ
// from the fit or stops differing. It is subscribed after renderActiveViewState, so a new view's
// panel is shown before it is drawn, once.
store.subscribe(
  (state) => [
    state.remote.snapshot !== null,
    state.view.activeView,
    state.view.compareOriginal,
    state.view.highlightOutside,
    differsFromFit(state.remote.snapshot),
    selectOfferedChecks(state).join(),
    selectShownGraphs(state),
    selectCheckInputs(state),
    selectSplitColumns(state),
    state.view.compareView,
    state.view.thresholdReading,
    // Only Exceedance reliability's view reads Mean reliability's answer, for its suggestions.
    isAddedGraphKey(state.view.activeView) && kindOf(state.view.activeView) === "check_exceedance"
      ? evidenceAt(state, "check_mean") : null,
    isGraphView(state.view.activeView) ? evidenceAt(state, state.view.activeView) : null,
    isGraphView(state.view.activeView) ? evidenceAt(state, drawnKey(state, state.view.activeView)) : null
  ],
  renderCheckPanel,
  (next, previous) => next.length === previous.length && next.every((item, index) => item === previous[index])
);
// Edit against fit's quantile mode, or By threshold, falls back to the mean where its answer on
// screen has none or refuses (state/compare_view.js), the one place that sends it.
store.subscribe(selectShownCompare, (payload) => store.update((state) => syncCompareView(state, payload)));
// A zoom draws the open check's plot alone again, from what it was drawn from; with no plot of
// it drawn, the check is drawn afresh.
store.subscribe(
  (state) => (isCheckReport(state.view.activeView) ? checkDomain(state, state.view.activeView) : null),
  (domain) => {
    if (!checkDrawing.zoom(store.getState().view.activeView, domain)) renderCheckPanel();
  }
);
// A check whose evidence reads other rows than its zoom was made on, a refit on other rows under
// the split's name included, is shown whole; its full redraw for that evidence ended its gestures.
store.subscribe(
  (state) => CHECK_REPORTS.map((report) => splitOf(checkPayload(state.request.evidence[report]))).join(" "),
  () => {
    for (const report of CHECK_REPORTS) {
      const split = splitOf(checkPayload(store.getState().request.evidence[report]));
      if (split) moveCheckViewport(report, { type: "replace", split });
    }
  }
);
// A chart hidden by a view or tab change lets the wheel go, once the page has drawn the change.
// The open check's gestures end with the check (views/check_drawing.js).
store.subscribe(
  (state) => `${state.view.activeView} ${state.view.termView}`,
  () => queueMicrotask(chartFocus.sync)
);
// A graph's view whose graph the choice no longer holds, removed here or in another window,
// gives way to the overview.
store.subscribe(
  graphViewGone,
  (gone) => {
    if (gone) void showView("assess");
  }
);
// The list hides the checks the model does not offer and flags those that left their band.
store.subscribe(
  assessListKey,
  () => assessList.render(store.getState().view.activeView, assessListChecks(store.getState()))
);
for (const name of REPORT_NAMES) {
  store.subscribe(
    (state) => state.request.evidence[name],
    (evidence, previous) => evidenceTiming.observe(name, evidence, previous)
  );
}
// Each body asked on open is timed by its kind, so its view can say how long the last read took
// whichever graph of the kind asked it.
store.subscribe(
  (state) => state.request.graphEvidence,
  (next, previous) => {
    for (const [key, evidence] of Object.entries(next)) {
      const kind = sceneKindOf(/** @type {any} */ (key));
      if (evidence && isOnOpenKey(key)) evidenceTiming.observe(kind, evidence, previous[key] ?? { status: "idle", sequence: 0 });
    }
  }
);

for (const input of summaryLevelDisplayInputs) {
  input.checked = input.value === selectSummaryLevelDisplay(store.getState());
}

// Tell this editor's other windows whenever the session here moves; the first
// snapshot is told by the hello below.
store.subscribe((state) => sessionKey(state.remote.snapshot), (_key, previous) => {
  if (previous) peer?.tell();
});

// An Assess window asks for its view's reports, which wait for the first
// snapshot, and never for the Editor's metrics and summary.
if (assessWindow) void showView(assessWindowView);
loadState().then(async () => {
  // This page may have missed a job's end while it was closed or loading.
  peer?.hello();
  // An Assess window opened on a view asked on open asks it now: the ask its showView made
  // came before the first snapshot, which an ask waits for, and so sent nothing.
  if (assessWindow) {
    askOpenView();
    return;
  }
  await refreshMetricsView();
  await refreshSummaryView();
}).catch((error) => {
  statusNode.textContent = error.message;
  statusNode.classList.add("is-error");
});
