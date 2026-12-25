/* Pure rules engine + small heuristic bot for the discovered ruleset:
 * 6x5, 5-in-a-row in h/v/d1/d2, place anywhere, flip (custodial sandwich) capture,
 * max_turns 50 (a full 30-cell board is a draw if nobody has five).
 * No DOM dependencies so it can be tested separately from the page.
 */
(function (root) {
  "use strict";

  var RULESET = {
    width: 6,
    height: 5,
    winLength: 5,
    directions: ["h", "v", "d1", "d2"],
    mode: "place",
    placement: "any",
    capture: "flip",
    maxTurns: 50,
    text: "6x5 5-in-row[d1/d2/h/v] mode=place place=any capture=flip max_turns=50"
  };
  var W = RULESET.width;
  var H = RULESET.height;
  var N = W * H;
  var K = RULESET.winLength;
  var DIRS = [[1, 0], [0, 1], [1, 1], [1, -1]];
  var ORTHO = [[1, 0], [-1, 0], [0, 1], [0, -1]];
  var WIN_SCORE = 1000000000;

  // All length-5 windows in the four line directions.
  var WINDOWS = [];
  for (var di = 0; di < DIRS.length; di++) {
    var dx = DIRS[di][0], dy = DIRS[di][1];
    for (var y0 = 0; y0 < H; y0++) {
      for (var x0 = 0; x0 < W; x0++) {
        var cells = [];
        var ok = true;
        for (var i = 0; i < K; i++) {
          var xx = x0 + i * dx, yy = y0 + i * dy;
          if (xx < 0 || xx >= W || yy < 0 || yy >= H) { ok = false; break; }
          cells.push(yy * W + xx);
        }
        if (ok) WINDOWS.push(cells);
      }
    }
  }

  function other(player) { return player === 1 ? 2 : 1; }

  function createState() {
    return {
      board: new Array(N).fill(0),
      turn: 1,
      ply: 0,
      result: null, // null ongoing, 1 X wins, 2 O wins, "draw"
      winningCells: [],
      lastMove: null,
      lastFlips: []
    };
  }

  function cellXY(cell) { return { x: cell % W, y: Math.floor(cell / W) }; }

  function cellName(cell) {
    var xy = cellXY(cell);
    return "ABCDEF"[xy.x] + String(xy.y + 1);
  }

  function emptyCells(board) {
    var out = [];
    for (var c = 0; c < N; c++) if (board[c] === 0) out.push(c);
    return out;
  }

  function findWinningCells(board, player) {
    for (var i = 0; i < WINDOWS.length; i++) {
      var win = WINDOWS[i];
      var all = true;
      for (var j = 0; j < win.length; j++) {
        if (board[win[j]] !== player) { all = false; break; }
      }
      if (all) return win.slice();
    }
    return [];
  }

  /* Opponent stones bracketed orthogonally through `cell` after it was filled.
   * `board` must already contain the newly placed stone at `cell`. All runs are
   * determined simultaneously on the same board before any flips are applied.
   */
  function flipsAfter(board, cell, player) {
    var opp = other(player);
    var xy = cellXY(cell);
    var captured = [];
    for (var d = 0; d < ORTHO.length; d++) {
      var dx = ORTHO[d][0], dy = ORTHO[d][1];
      var run = [];
      var x = xy.x + dx, y = xy.y + dy;
      while (x >= 0 && x < W && y >= 0 && y < H) {
        var c = y * W + x;
        if (board[c] === opp) {
          run.push(c);
          x += dx;
          y += dy;
        } else {
          if (board[c] === player && run.length > 0) {
            for (var r = 0; r < run.length; r++) captured.push(run[r]);
          }
          break;
        }
      }
    }
    return captured;
  }

  /* Opponent stones that would flip if `player` placed at empty `cell`. */
  function previewFlips(board, cell, player) {
    if (cell < 0 || cell >= N || board[cell] !== 0) return [];
    var temp = board.slice();
    temp[cell] = player;
    return flipsAfter(temp, cell, player);
  }

  function applyMove(state, cell) {
    if (state.result !== null) throw new Error("game is over");
    if (cell < 0 || cell >= N || state.board[cell] !== 0) throw new Error("illegal cell");
    var board = state.board.slice();
    var mover = state.turn;
    board[cell] = mover;
    var flips = flipsAfter(board, cell, mover);
    for (var i = 0; i < flips.length; i++) board[flips[i]] = mover;
    var win = findWinningCells(board, mover);
    var ply = state.ply + 1;
    var result = null;
    if (win.length > 0) result = mover;
    else if (ply >= RULESET.maxTurns || emptyCells(board).length === 0) result = "draw";
    return {
      board: board,
      turn: other(mover),
      ply: ply,
      result: result,
      winningCells: win,
      lastMove: cell,
      lastFlips: flips
    };
  }

  // ---- small heuristic bot (no model weights; just for practice) ----------

  var SHAPE = [0, 1, 6, 30, 180, WIN_SCORE];

  function evaluateBoard(board, me) {
    var opp = other(me);
    var score = 0;
    for (var i = 0; i < WINDOWS.length; i++) {
      var win = WINDOWS[i];
      var mine = 0, theirs = 0;
      for (var j = 0; j < win.length; j++) {
        var v = board[win[j]];
        if (v === me) mine++;
        else if (v === opp) theirs++;
      }
      if (theirs === 0) score += SHAPE[mine];
      if (mine === 0) score -= SHAPE[theirs] * 1.05;
      if (mine > 0 && theirs > 0) score += 0.2 * (mine - theirs);
    }
    return score;
  }

  function moveOrderScore(state, cell) {
    var flips = previewFlips(state.board, cell, state.turn).length;
    var xy = cellXY(cell);
    var cx = (W - 1) / 2, cy = (H - 1) / 2;
    var central = -(Math.abs(xy.x - cx) + Math.abs(xy.y - cy));
    return flips * 10 + central;
  }

  function orderedMoves(state) {
    var moves = emptyCells(state.board);
    var turn = state.turn;
    moves.sort(function (a, b) {
      return moveOrderScore(state, b) - moveOrderScore(state, a);
    });
    return moves;
  }

  /* Minimax with alpha-beta pruning, utility from `root` perspective. */
  function search(state, depth, alpha, beta, root, plies) {
    if (depth === 0) return evaluateBoard(state.board, root);
    var maximizing = state.turn === root;
    var moves = orderedMoves(state);
    if (maximizing) {
      var bestMax = -Infinity;
      for (var i = 0; i < moves.length; i++) {
        var ns = applyMove(state, moves[i]);
        var val;
        if (ns.result === root) val = WIN_SCORE - (plies + 1);
        else if (ns.result === "draw") val = 0;
        else if (ns.result !== null) val = -WIN_SCORE + (plies + 1);
        else val = search(ns, depth - 1, alpha, beta, root, plies + 1);
        if (val > bestMax) bestMax = val;
        if (bestMax > alpha) alpha = bestMax;
        if (alpha >= beta) break;
      }
      return bestMax;
    } else {
      var bestMin = Infinity;
      for (var j = 0; j < moves.length; j++) {
        var ns2 = applyMove(state, moves[j]);
        var val2;
        if (ns2.result === root) val2 = WIN_SCORE - (plies + 1);
        else if (ns2.result === "draw") val2 = 0;
        else if (ns2.result !== null) val2 = -WIN_SCORE + (plies + 1);
        else val2 = search(ns2, depth - 1, alpha, beta, root, plies + 1);
        if (val2 < bestMin) bestMin = val2;
        if (bestMin < beta) beta = bestMin;
        if (alpha >= beta) break;
      }
      return bestMin;
    }
  }

  /* Choose a move for state.turn. depth = number of plies searched including
   * the chosen move; defaults to 3 (or 4 when the board gets crowded).
   */
  function chooseBotMove(state, options) {
    if (state.result !== null) throw new Error("game is over");
    var root = state.turn;
    var empties = emptyCells(state.board).length;
    var depth = (options && options.depth) || (empties <= 14 ? 4 : 3);
    var moves = orderedMoves(state);
    var bestMove = moves[0];
    var bestScore = -Infinity;
    var alpha = -Infinity;
    for (var i = 0; i < moves.length; i++) {
      var ns = applyMove(state, moves[i]);
      var val;
      if (ns.result === root) val = WIN_SCORE;
      else if (ns.result === "draw") val = 0;
      else val = search(ns, depth - 1, alpha, Infinity, root, 1);
      // tiny jitter breaks ties between equivalent moves
      val += (Math.random() - 0.5) * 0.02;
      if (val > bestScore) {
        bestScore = val;
        bestMove = moves[i];
        if (val > alpha + 0.02) alpha = val;
      }
      if (bestScore >= WIN_SCORE - 10) break;
    }
    return bestMove;
  }

  var api = {
    RULESET: RULESET,
    W: W,
    H: H,
    N: N,
    K: K,
    WINDOWS: WINDOWS,
    other: other,
    createState: createState,
    cellXY: cellXY,
    cellName: cellName,
    emptyCells: emptyCells,
    findWinningCells: findWinningCells,
    flipsAfter: flipsAfter,
    previewFlips: previewFlips,
    applyMove: applyMove,
    evaluateBoard: evaluateBoard,
    chooseBotMove: chooseBotMove,
    WIN_SCORE: WIN_SCORE
  };
  root.FiveFlip = api;
})(typeof window !== "undefined" ? window : globalThis);
