(function () {
  "use strict";

  var G = window.FiveFlip;
  var HUMAN = 1;
  var BOT = 2;
  var STORAGE_KEY = "fiveflip-scores-v1";

  var els = {
    board: document.getElementById("board"),
    turnBadge: document.getElementById("turnBadge"),
    turnDisc: document.getElementById("turnDisc"),
    turnText: document.getElementById("turnText"),
    moveCount: document.getElementById("moveCount"),
    newGameBtn: document.getElementById("newGameBtn"),
    undoBtn: document.getElementById("undoBtn"),
    modeSelect: document.getElementById("modeSelect"),
    modeNote: document.getElementById("modeNote"),
    scoreX: document.getElementById("scoreX"),
    scoreO: document.getElementById("scoreO"),
    scoreD: document.getElementById("scoreD"),
    moveLog: document.getElementById("moveLog"),
    emptyLog: document.getElementById("emptyLog")
  };

  var mode = "bot";
  var state = G.createState();
  var history = []; // states before each move
  var moves = []; // { cell, player, flips: [cells flipped by this move] }
  var scores = loadScores();
  var resultRecorded = false;
  var botThinking = false;
  var botTimer = null;
  var botToken = 0;
  var previewCell = null;
  var previewTargets = [];
  var cells = [];

  var NOTE_BOT =
    "You play X. The bot plays O with a small built-in heuristic — not the trained model. " +
    "Hover an empty square to preview which stones would flip.";
  var NOTE_HUMAN =
    "Pass and play: X and O take turns on this device. Hover an empty square to preview which stones would flip.";

  function loadScores() {
    try {
      var raw = window.localStorage.getItem(STORAGE_KEY);
      if (raw) {
        var o = JSON.parse(raw);
        if (
          o &&
          Number.isFinite(o.x) && o.x >= 0 &&
          Number.isFinite(o.o) && o.o >= 0 &&
          Number.isFinite(o.draws) && o.draws >= 0
        ) {
          return { x: Math.floor(o.x), o: Math.floor(o.o), draws: Math.floor(o.draws) };
        }
      }
    } catch (e) {
      /* localStorage may be unavailable on file:// in some browsers */
    }
    return { x: 0, o: 0, draws: 0 };
  }

  function persistScores() {
    try {
      window.localStorage.setItem(STORAGE_KEY, JSON.stringify(scores));
    } catch (e) {
      /* ignore */
    }
  }

  function buildBoard() {
    els.board.innerHTML = "";
    cells = [];
    for (var i = 0; i < G.N; i++) {
      (function (cell) {
        var btn = document.createElement("button");
        btn.type = "button";
        btn.className = "cell empty";
        btn.dataset.cell = String(cell);
        btn.setAttribute("role", "gridcell");
        btn.addEventListener("click", function () { onCellClick(cell); });
        btn.addEventListener("mouseenter", function () { setPreview(cell); });
        btn.addEventListener("mouseleave", function () { clearPreview(); });
        btn.addEventListener("focus", function () { setPreview(cell); });
        btn.addEventListener("blur", function () { clearPreview(); });
        els.board.appendChild(btn);
        cells.push(btn);
      })(i);
    }
  }

  function clearPreviewClasses() {
    for (var i = 0; i < cells.length; i++) {
      cells[i].classList.remove("preview", "preview-flip");
    }
  }

  function clearPreview() {
    clearPreviewClasses();
    previewCell = null;
    previewTargets = [];
  }

  function setPreview(cell) {
    if (state.result !== null || botThinking) { clearPreview(); return; }
    if (mode === "bot" && state.turn === BOT) { clearPreview(); return; }
    if (state.board[cell] !== 0) { clearPreview(); return; }
    var targets = G.previewFlips(state.board, cell, state.turn);
    clearPreviewClasses();
    previewCell = cell;
    previewTargets = targets;
    cells[cell].classList.add("preview");
    for (var i = 0; i < targets.length; i++) {
      cells[targets[i]].classList.add("preview-flip");
    }
  }

  function recordResult(result) {
    if (result === 1) scores.x += 1;
    else if (result === 2) scores.o += 1;
    else scores.draws += 1;
    persistScores();
  }

  function unrecordResult(result) {
    if (result === 1) scores.x = Math.max(0, scores.x - 1);
    else if (result === 2) scores.o = Math.max(0, scores.o - 1);
    else scores.draws = Math.max(0, scores.draws - 1);
    persistScores();
  }

  function render() {
    var locked =
      state.result !== null ||
      botThinking ||
      (mode === "bot" && state.turn === BOT && state.result === null);

    els.board.classList.toggle("locked", locked);
    els.board.classList.toggle("turn-x", state.result === null && state.turn === 1 && !botThinking);
    els.board.classList.toggle("turn-o", state.result === null && state.turn === 2 && !botThinking);

    clearPreviewClasses();
    previewCell = null;
    previewTargets = [];

    var flipSet = {};
    for (var f = 0; f < state.lastFlips.length; f++) flipSet[state.lastFlips[f]] = true;
    var winSet = {};
    for (var w = 0; w < state.winningCells.length; w++) winSet[state.winningCells[w]] = true;

    for (var i = 0; i < G.N; i++) {
      var cell = cells[i];
      var v = state.board[i];
      cell.className = "cell";
      if (v === 0) cell.classList.add("empty");
      else cell.classList.add("filled", v === 1 ? "x" : "o");
      if (i === state.lastMove) cell.classList.add("last-move");
      if (winSet[i]) cell.classList.add("win");
      cell.disabled = locked || v !== 0;
      cell.setAttribute(
        "aria-label",
        G.cellName(i) + ", " + (v === 0 ? "empty" : v === 1 ? "X" : "O")
      );
      cell.textContent = "";
      if (v !== 0) {
        var disc = document.createElement("span");
        disc.className = "disc " + (v === 1 ? "x" : "o") + (flipSet[i] ? " flipped" : "");
        cell.appendChild(disc);
      }
    }

    // status row
    var discClass, text;
    var finished = state.result !== null;
    if (state.result === 1) { discClass = "x"; text = "X wins!"; }
    else if (state.result === 2) { discClass = "o"; text = "O wins!"; }
    else if (state.result === "draw") { discClass = "draw"; text = "Draw — board full"; }
    else if (botThinking) { discClass = "o"; text = "O is thinking…"; }
    else { discClass = state.turn === 1 ? "x" : "o"; text = (state.turn === 1 ? "X" : "O") + " to move"; }
    els.turnDisc.className = "disc small " + discClass;
    els.turnText.textContent = text;
    els.turnBadge.classList.toggle("win", finished && state.result !== "draw");
    els.turnBadge.classList.toggle("draw", state.result === "draw");
    els.moveCount.textContent = "Move " + state.ply + " / " + G.RULESET.maxTurns;

    els.undoBtn.disabled = botThinking || history.length === 0;
    els.scoreX.textContent = String(scores.x);
    els.scoreO.textContent = String(scores.o);
    els.scoreD.textContent = String(scores.draws);

    renderMoveLog();
  }

  function renderMoveLog() {
    els.moveLog.textContent = "";
    els.emptyLog.hidden = moves.length > 0;
    for (var i = 0; i < moves.length; i++) {
      var m = moves[i];
      var li = document.createElement("li");

      var num = document.createElement("span");
      num.className = "num";
      num.textContent = String(i + 1).padStart(2, "0");

      var disc = document.createElement("span");
      disc.className = "disc tiny " + (m.player === 1 ? "x" : "o");

      var coord = document.createElement("span");
      coord.className = "coord";
      coord.textContent = G.cellName(m.cell);

      li.appendChild(num);
      li.appendChild(disc);
      li.appendChild(coord);

      if (m.flips.length > 0) {
        var flips = document.createElement("span");
        flips.className = "flips";
        flips.textContent = "flip " + m.flips.length;
        li.appendChild(flips);
      }
      els.moveLog.appendChild(li);
    }
    if (moves.length > 0) els.moveLog.scrollTop = els.moveLog.scrollHeight;
  }

  function scheduleBot() {
    botThinking = true;
    var token = ++botToken;
    botTimer = window.setTimeout(function () {
      if (token !== botToken) return;
      botTimer = null;
      botThinking = false;
      var cell;
      try {
        cell = G.chooseBotMove(state);
      } catch (e) {
        return;
      }
      makeMove(cell);
    }, 420);
  }

  function clearBotTimer() {
    botToken++;
    botThinking = false;
    if (botTimer !== null) {
      window.clearTimeout(botTimer);
      botTimer = null;
    }
  }

  function makeMove(cell) {
    history.push(state);
    var mover = state.turn;
    var next = G.applyMove(state, cell);
    moves.push({ cell: cell, player: mover, flips: next.lastFlips.slice() });
    state = next;
    if (state.result !== null && !resultRecorded) {
      recordResult(state.result);
      resultRecorded = true;
    }
    clearPreview();
    if (state.result === null && mode === "bot" && state.turn === BOT) {
      scheduleBot();
    }
    render();
  }

  function onCellClick(cell) {
    if (state.result !== null || botThinking) return;
    if (mode === "bot" && state.turn !== HUMAN) return;
    if (state.board[cell] !== 0) return;
    makeMove(cell);
  }

  function undo() {
    if (botThinking || history.length === 0) return;
    if (state.result !== null && resultRecorded) {
      unrecordResult(state.result);
      resultRecorded = false;
    }
    if (mode === "human") {
      state = history.pop();
      moves.pop();
    } else {
      // step back to the last position where the human was to move
      while (history.length > 0) {
        var prev = history.pop();
        moves.pop();
        state = prev;
        if (state.turn === HUMAN) break;
      }
    }
    clearPreview();
    render();
  }

  function newGame() {
    clearBotTimer();
    state = G.createState();
    history = [];
    moves = [];
    resultRecorded = false;
    clearPreviewClasses();
    previewCell = null;
    previewTargets = [];
    render();
  }

  function onModeChange() {
    mode = els.modeSelect.value;
    els.modeNote.textContent = mode === "bot" ? NOTE_BOT : NOTE_HUMAN;
    newGame();
  }

  buildBoard();
  els.newGameBtn.addEventListener("click", newGame);
  els.undoBtn.addEventListener("click", undo);
  els.modeSelect.addEventListener("change", onModeChange);
  els.modeNote.textContent = mode === "bot" ? NOTE_BOT : NOTE_HUMAN;
  render();
})();
