(() => {
  const HISTORY_STORAGE_KEY = "bpb_buy_arena_history_v1";
  const MAX_HISTORY_RUNS = 20;

  const SUBCLASS_ZH = {
    Vampiress: "吸血鬼",
    Alchemist: "炼金术士",
    Venomancer: "毒师",
    Hexblade: "咒刃",
    Witchdoctor: "巫医",
    Ranger: "游侠",
    Reaper: "收割者",
    Berserker: "狂战士",
    Pyromancer: "火焰魔导士",
    Mage: "法师",
    Adventurer: "冒险者",
    Engineer: "工程师",
  };

  const CHAR_ZH = {
    Reaper: "收割者",
    Ranger: "游侠",
    Berserker: "狂战士",
    Pyromancer: "火焰魔导士",
    Mage: "法师",
    Adventurer: "冒险者",
    Engineer: "工程师",
  };

  const state = {
    meta: { tiers: [], modes: [], checkpoints: [] },
    selectedTier: "diamond",
    selectedFamily: "ladder_v3",
    lastCkptByFamily: {},
    running: false,
    boardView: "dual", // "dual" | "player" | "opponent"
    history: [], // array of { id, createdAt, summary, rounds }
    activeRunId: null,
    activeRun: null, // live or selected { id, summary, rounds }
    selectedRound: 1,
    userPickedRound: false,
    playerCtx: null,
    oppCtx: null,
  };

  const el = {
    tierSelect: document.getElementById("buyTierSelect"),
    familyTabs: document.getElementById("buyFamilyTabs"),
    ckptSelect: document.getElementById("buyCkptSelect"),
    modeSelect: document.getElementById("buyModeSelect"),
    ruleSelect: document.getElementById("buyRuleSelect"),
    tempSelect: document.getElementById("buyTempSelect"),
    seedInput: document.getElementById("buySeedInput"),
    startBtn: document.getElementById("buyStartBtn"),
    startBtnText: document.getElementById("buyStartBtnText"),
    tierStrip: document.getElementById("buyTierStrip"),
    historyCount: document.getElementById("buyHistoryCount"),
    historyList: document.getElementById("buyHistoryList"),
    clearHistoryBtn: document.getElementById("buyClearHistoryBtn"),
    errorBanner: document.getElementById("buyErrorBanner"),
    runHeader: document.getElementById("buyRunHeader"),
    roundStrip: document.getElementById("buyRoundStrip"),
    roundNavLabel: document.getElementById("buyRoundNavLabel"),
    prevRoundBtn: document.getElementById("buyPrevRoundBtn"),
    nextRoundBtn: document.getElementById("buyNextRoundBtn"),
    roundHeadline: document.getElementById("buyRoundHeadline"),
    statusBadge: document.getElementById("buyRunStatusBadge"),
    boardViewTabs: document.getElementById("buyBoardViewTabs"),
    toggleBagBorders: document.getElementById("buyToggleBagBorders"),
    toggleAllStars: document.getElementById("buyToggleAllStars"),
    toggleLabels: document.getElementById("buyToggleLabels"),
    boardsGrid: document.getElementById("buyBoardsGrid"),
    playerCard: document.getElementById("buyPlayerCard"),
    oppCard: document.getElementById("buyOppCard"),
    playerSubBadge: document.getElementById("buyPlayerSubBadge"),
    playerBoardMeta: document.getElementById("buyPlayerBoardMeta"),
    playerOverflow: document.getElementById("buyPlayerOverflow"),
    playerOverflowCount: document.getElementById("buyPlayerOverflowCount"),
    playerOverflowList: document.getElementById("buyPlayerOverflowList"),
    oppTitle: document.getElementById("buyOppTitle"),
    oppRating: document.getElementById("buyOppRating"),
    oppBoardMeta: document.getElementById("buyOppBoardMeta"),
    oppOverflow: document.getElementById("buyOppOverflow"),
    oppOverflowCount: document.getElementById("buyOppOverflowCount"),
    oppOverflowList: document.getElementById("buyOppOverflowList"),
    battleBody: document.getElementById("buyBattleBody"),
    inspectorCard: document.getElementById("buyInspectorCard"),
    shopGoldSummary: document.getElementById("buyShopGoldSummary"),
    shopLogBody: document.getElementById("buyShopLogBody"),
  };

  function S() {
    return window.BPBShared;
  }

  function showError(msg) {
    if (!msg) {
      el.errorBanner.classList.add("hidden");
      el.errorBanner.textContent = "";
      return;
    }
    el.errorBanner.textContent = msg;
    el.errorBanner.classList.remove("hidden");
  }

  function setStatus(kind, text) {
    el.statusBadge.className = `status-pill ${kind}`;
    el.statusBadge.textContent = text;
  }

  function itemZh(id) {
    const m = S().getItemMeta(id);
    return m ? m.zh : id;
  }

  function formatSubclass(sub) {
    if (!sub) return "";
    return SUBCLASS_ZH[sub] ? `${SUBCLASS_ZH[sub]} (${sub})` : sub;
  }

  function formatChar(ch) {
    return CHAR_ZH[ch] || ch || "未知";
  }

  function formatTimeShort(ts) {
    try {
      const d = new Date(ts);
      const hh = String(d.getHours()).padStart(2, "0");
      const mm = String(d.getMinutes()).padStart(2, "0");
      const ss = String(d.getSeconds()).padStart(2, "0");
      return `${hh}:${mm}:${ss}`;
    } catch {
      return "";
    }
  }

  function computeBuyCellPx() {
    const gridW = el.boardsGrid ? el.boardsGrid.clientWidth : 900;
    const isDual = state.boardView === "dual" && window.innerWidth > 960;
    const perCardW = isDual ? Math.floor((gridW - 14) / 2) - 24 : Math.max(340, gridW - 40);
    const cellFromW = Math.floor(perCardW / (S().COLS + 0.9));
    const availH = Math.max(240, window.innerHeight - 460);
    const cellFromH = Math.floor(availH / (S().ROWS + 0.9));
    return Math.max(28, Math.min(68, isDual ? cellFromW : Math.min(cellFromW, cellFromH)));
  }

  function ensureBoardContexts() {
    if (state.playerCtx && state.oppCtx) return;
    const getOptions = () => ({
      bagBorders: el.toggleBagBorders.checked,
      allStars: el.toggleAllStars.checked,
      labels: el.toggleLabels.checked,
    });
    const onInspect = (_ctx, _idx, html) => {
      if (html) {
        el.inspectorCard.innerHTML = html;
      }
    };

    state.playerCtx = S().createBoardRenderer({
      stageEl: document.getElementById("buyPlayerStage"),
      layerBase: document.getElementById("bpLayerBase"),
      layerBags: document.getElementById("bpLayerBags"),
      layerSlots: document.getElementById("bpLayerSlots"),
      layerBagBorders: document.getElementById("bpLayerBagBorders"),
      layerItems: document.getElementById("bpLayerItems"),
      layerStars: document.getElementById("bpLayerStars"),
      layerLabels: document.getElementById("bpLayerLabels"),
      layerHitbox: document.getElementById("bpLayerHitbox"),
      inspectorEl: el.inspectorCard,
      getOptions,
      computeCellPx: computeBuyCellPx,
      onInspect,
    });

    state.oppCtx = S().createBoardRenderer({
      stageEl: document.getElementById("buyOppStage"),
      layerBase: document.getElementById("boLayerBase"),
      layerBags: document.getElementById("boLayerBags"),
      layerSlots: document.getElementById("boLayerSlots"),
      layerBagBorders: document.getElementById("boLayerBagBorders"),
      layerItems: document.getElementById("boLayerItems"),
      layerStars: document.getElementById("boLayerStars"),
      layerLabels: document.getElementById("boLayerLabels"),
      layerHitbox: document.getElementById("boLayerHitbox"),
      inspectorEl: el.inspectorCard,
      getOptions,
      computeCellPx: computeBuyCellPx,
      onInspect,
    });
  }

  function loadHistoryFromStorage() {
    try {
      const raw = localStorage.getItem(HISTORY_STORAGE_KEY);
      if (!raw) return;
      const parsed = JSON.parse(raw);
      if (Array.isArray(parsed)) {
        state.history = parsed.filter((x) => x && x.summary && Array.isArray(x.rounds));
      }
    } catch {
      state.history = [];
    }
  }

  function saveHistoryToStorage() {
    let list = state.history.slice(0, MAX_HISTORY_RUNS);
    while (list.length > 0) {
      try {
        localStorage.setItem(HISTORY_STORAGE_KEY, JSON.stringify(list));
        state.history = list;
        return;
      } catch {
        list.pop();
      }
    }
  }

  function inferFamily(summary) {
    if (!summary) return "ladder_v2";
    if (summary.ckpt_family) return summary.ckpt_family;
    const ck = String(summary.ckpt || "").toLowerCase();
    if (ck.startsWith("ladder_v3/")) return "ladder_v3";
    if (ck.startsWith("ladder_v2/")) return "ladder_v2";
    if (ck.startsWith("ladder_v1/")) return "ladder_v1";
    return "bc";
  }

  function familyBadgeHtml(family) {
    if (family === "ladder_v3") return '<span class="model-fam-badge v3">v3</span>';
    if (family === "ladder_v2") return '<span class="model-fam-badge v2">v2</span>';
    if (family === "ladder_v1") return '<span class="model-fam-badge v1">v1</span>';
    return '<span class="model-fam-badge bc">BC</span>';
  }

  function setBuyFamily(family) {
    const ckpts = state.meta.checkpoints || [];
    const hasV3 = ckpts.some((c) => c.family === "ladder_v3");
    const hasV2 = ckpts.some((c) => c.family === "ladder_v2");

    let target = family || "all";
    if (target === "ladder_v3" && !hasV3) target = hasV2 ? "ladder_v2" : "all";
    if (target === "ladder_v2" && !hasV2) target = hasV3 ? "ladder_v3" : "all";
    state.selectedFamily = target;

    if (el.familyTabs) {
      for (const btn of el.familyTabs.querySelectorAll(".family-tab")) {
        const fam = btn.dataset.family;
        if (fam === "ladder_v3") btn.disabled = !hasV3;
        if (fam === "ladder_v2") btn.disabled = !hasV2;
        btn.classList.toggle("active", fam === target);
      }
    }

    const prevId = el.ckptSelect.value;
    const filtered = target === "all" ? ckpts : ckpts.filter((c) => c.family === target);
    const list = filtered.length ? filtered : ckpts;

    el.ckptSelect.innerHTML = list.length
      ? list.map((c) => `<option value="${c.id}">${c.label}</option>`).join("")
      : '<option value="">未发现检查点</option>';

    if (list.length > 0) {
      const remembered = state.lastCkptByFamily[target];
      const keepPrev = target === "all" && list.some((c) => c.id === prevId);
      const chosenId = (remembered && list.some((c) => c.id === remembered))
        ? remembered
        : (keepPrev ? prevId : list[0].id);
      el.ckptSelect.value = chosenId;
      state.lastCkptByFamily[target] = chosenId;
    }
  }

  function renderTierStrip() {
    const tiers = state.meta.tiers || [];
    el.tierStrip.innerHTML = tiers
      .map((t) => {
        const active = t.id === state.selectedTier ? "active" : "";
        return `
          <button type="button" class="tier-pill ${active}" data-tier="${t.id}" style="--tier-color:${t.color}">
            <img src="/tiles/${t.emblem}" alt="${t.zh}" />
            <span>${t.zh}</span>
          </button>
        `;
      })
      .join("");
  }

  function setSelectedTier(tierId) {
    state.selectedTier = tierId;
    if (el.tierSelect.value !== tierId) {
      el.tierSelect.value = tierId;
    }
    renderTierStrip();
  }

  function renderHistoryList() {
    el.historyCount.textContent = `(${state.history.length})`;
    if (state.history.length === 0) {
      el.historyList.innerHTML =
        '<div class="storage-empty">暂无对战记录，选择段位后点击“让 AI 打一局”即可完整模拟 18 回合天梯并保存历史回放。</div>';
      return;
    }
    el.historyList.innerHTML = state.history
      .map((run) => {
        const s = run.summary;
        const isSel = run.id === state.activeRunId ? "selected" : "";
        const winCls = s.wins >= 15 ? "w15" : s.wins >= 10 ? "w10" : "";
        const tris = Array.from({ length: 18 }, (_, i) => {
          const rr = run.rounds[i];
          if (!rr) return '<span class="mini-tri empty"></span>';
          const src = rr.won
            ? "/tiles/RoundResultTriangle.png"
            : "/tiles/RoundResultTriangle_Loss.png";
          return `<img class="mini-tri" src="${src}" alt="R${i + 1}" />`;
        }).join("");
        const subTxt = s.subclass ? formatSubclass(s.subclass) : "未转职";
        const famBadge = familyBadgeHtml(inferFamily(s));
        return `
          <div class="history-entry ${isSel}" data-run-id="${run.id}">
            <div class="history-entry-top">
              <div class="history-entry-left">
                <img class="history-emblem" src="/tiles/${s.tier_emblem}" alt="${s.tier_zh}" />
                <img class="history-char" src="/tiles/ReaperIcon.png" alt="收割者" />
                <div>
                  <div class="history-title">
                    <span style="color:${s.tier_color}">${s.tier_zh}</span>
                    ${famBadge}
                    <span class="history-sub">${subTxt}</span>
                  </div>
                  <div class="history-meta">${formatTimeShort(run.createdAt)} · ${s.mode} · #${s.seed}</div>
                </div>
              </div>
              <div class="history-badges">
                <span class="history-wins ${winCls}">
                  <img src="/tiles/Trophy.png" alt="胜场" />
                  ${s.wins}胜
                </span>
                <span class="history-hearts">
                  <img src="/tiles/${s.survival ? "SurvivalSkull.png" : "Heart.png"}" alt="生命" />
                  ${s.hearts}/5
                </span>
              </div>
            </div>
            <div class="history-mini-tris">${tris}</div>
          </div>
        `;
      })
      .join("");
  }

  function renderRunHeader() {
    const run = state.activeRun;
    if (!run || !run.summary) {
      el.runHeader.innerHTML = `
        <div class="buy-run-empty">
          选择上方段位（青铜 ~ 大师+）并点击 <strong>让 AI 打一局</strong>，AI 将从第 1 回合开始商店购买、刷新、合成、摆盘并挑战该段位真实玩家，完整记录每回合胜负与双棋盘回放。
        </div>
      `;
      return;
    }
    const s = run.summary;
    const heartsHtml = Array.from({ length: 5 }, (_, i) => {
      const filled = i < s.hearts;
      return `<img class="hud-heart ${filled ? "filled" : "empty"}" src="/tiles/${filled ? "Heart.png" : "Heart_Slot.png"}" alt="心" />`;
    }).join("");
    const clearTag = s.wins >= 15
      ? '<span class="run-pill w15">15胜达成</span>'
      : s.cleared_10
        ? '<span class="run-pill w10">10胜通关</span>'
        : "";
    const survTag = s.survival
      ? '<span class="run-pill surv"><img src="/tiles/SurvivalSkull.png" alt="生存" /> 生存模式</span>'
      : "";
    const ruleLabel = s.rule_mode === "symmetric" ? "对称大师规则" : "天梯真实规则";
    const famBadge = familyBadgeHtml(inferFamily(s));
    el.runHeader.innerHTML = `
      <div class="run-header-left">
        <img class="run-emblem" src="/tiles/${s.tier_emblem}" alt="${s.tier_zh}" />
        <img class="run-char-icon" src="/tiles/ReaperIcon.png" alt="收割者" />
        <div class="run-identity">
          <div class="run-id-top">
            <span class="run-tier-name" style="color:${s.tier_color}">${s.tier_zh}段位</span>
            <span class="run-hero-name">收割者 (Reaper)</span>
            ${famBadge}
            ${s.subclass ? `<span class="run-sub-pill">${formatSubclass(s.subclass)}</span>` : ""}
            ${clearTag}
            ${survTag}
          </div>
          <div class="run-id-sub">
            模型: ${s.ckpt} · ${s.mode} · ${ruleLabel} · T=${Number(s.temperature || 0).toFixed(1)} · Seed #${s.seed} · 耗时 ${s.elapsed_s}s
          </div>
        </div>
      </div>
      <div class="run-header-right">
        <div class="run-trophy-box">
          <img src="/tiles/Trophy.png" alt="胜场" />
          <div class="run-trophy-num">${s.wins}<span> 胜 ${s.losses} 负</span></div>
        </div>
        <div class="run-hearts-box" title="剩余生命值">
          <div class="run-hearts-row">${heartsHtml}</div>
          <div class="run-hearts-text">第 ${s.rounds_played} 回合 · 剩余 ${s.hearts}/5 心</div>
        </div>
      </div>
    `;
  }

  function renderRoundStrip() {
    const run = state.activeRun;
    const rounds = run ? run.rounds : [];
    const maxPlayed = rounds.length;
    el.prevRoundBtn.disabled = !run || state.selectedRound <= 1;
    el.nextRoundBtn.disabled = !run || state.selectedRound >= maxPlayed;
    el.roundNavLabel.textContent = run
      ? `第 ${state.selectedRound} / ${maxPlayed} 回合`
      : "回合时间轴 (1 ~ 18)";

    el.roundStrip.innerHTML = Array.from({ length: 18 }, (_, i) => {
      const rNum = i + 1;
      const rr = rounds[i];
      const isActive = run && rNum === state.selectedRound;
      if (!rr) {
        return `
          <button type="button" class="round-slot unplayed" disabled>
            <span class="round-slot-num">R${rNum}</span>
            <span class="round-slot-blank">—</span>
            ${rNum === 8 ? '<span class="round-milestone">转职</span>' : ""}
          </button>
        `;
      }
      const triSrc = rr.won
        ? "/tiles/RoundResultTriangle.png"
        : "/tiles/RoundResultTriangle_Loss.png";
      const evs = rr.events || [];
      const badge = evs.includes("survival_entered")
        ? '<span class="round-milestone surv">生存</span>'
        : rNum === 8
          ? '<span class="round-milestone">转职</span>'
          : "";
      return `
        <button type="button" class="round-slot ${rr.won ? "win" : "loss"} ${isActive ? "active" : ""}" data-round="${rNum}" title="第 ${rNum} 回合 · ${rr.won ? "胜利" : "战败"}">
          ${isActive ? '<img class="round-cursor" src="/tiles/RoundResultCursor.png" alt="当前" />' : ""}
          <span class="round-slot-num">R${rNum}</span>
          <img class="round-tri" src="${triSrc}" alt="${rr.won ? "胜" : "负"}" />
          <span class="round-wl">${rr.won ? "胜" : "负"}</span>
          ${badge}
        </button>
      `;
    }).join("");
  }

  function renderOverflow(boxEl, countEl, listEl, board) {
    const storage = (board && board.storage) || [];
    if (storage.length === 0) {
      boxEl.classList.add("hidden");
      listEl.innerHTML = "";
      return;
    }
    boxEl.classList.remove("hidden");
    countEl.textContent = `${storage.length} 件`;
    listEl.innerHTML = storage
      .map((st) => {
        const meta = S().getItemMeta(st.id);
        if (!meta) return `<span class="overflow-chip">${st.id}</span>`;
        return `<span class="overflow-chip">${S().thumbHtml(meta, "overflow-chip-thumb")}${meta.zh} (${meta.size}格)</span>`;
      })
      .join("");
  }

  function renderBattleDetails(rr) {
    const b = rr.battle;
    const pPct = b.player_max_hp > 0 ? Math.max(0, Math.min(100, (b.player_hp / b.player_max_hp) * 100)) : 0;
    const oPct = b.opponent_max_hp > 0 ? Math.max(0, Math.min(100, (b.opponent_hp / b.opponent_max_hp) * 100)) : 0;
    const resCls = rr.won ? "win" : "loss";
    el.battleBody.innerHTML = `
      <div class="battle-result-banner ${resCls}">
        <strong>${rr.won ? "🏆 VICTORY · 本回合胜利" : "💔 DEFEAT · 本回合战败（损失 1 颗心）"}</strong>
        <span>用时 ${b.combat_time}s${b.timed_out ? " (超时)" : ""}</span>
      </div>
      <div class="battle-hp-rows">
        <div class="battle-hp-row">
          <div class="battle-hp-label">
            <span>我方剩余血量</span>
            <strong>${b.player_hp} / ${b.player_max_hp}${b.player_block > 0 ? ` (+${b.player_block}盾)` : ""}</strong>
          </div>
          <div class="hp-bar-track"><div class="hp-bar-fill player" style="width:${pPct.toFixed(1)}%"></div></div>
        </div>
        <div class="battle-hp-row">
          <div class="battle-hp-label">
            <span>对手剩余血量</span>
            <strong>${b.opponent_hp} / ${b.opponent_max_hp}${b.opponent_block > 0 ? ` (+${b.opponent_block}盾)` : ""}</strong>
          </div>
          <div class="hp-bar-track"><div class="hp-bar-fill opp" style="width:${oPct.toFixed(1)}%"></div></div>
        </div>
      </div>
      <div class="battle-stats-grid">
        <div class="bstat"><span>我方总伤害</span><strong>${b.player_damage_dealt}</strong></div>
        <div class="bstat"><span>对手总伤害</span><strong>${b.opponent_damage_dealt}</strong></div>
        <div class="bstat"><span>我方治疗</span><strong>${b.player_healing_done}</strong></div>
        <div class="bstat"><span>对手治疗</span><strong>${b.opponent_healing_done}</strong></div>
        <div class="bstat"><span>暴击 (我/敌)</span><strong>${b.player_crits} / ${b.opponent_crits}</strong></div>
        <div class="bstat"><span>未命中 (我/敌)</span><strong>${b.player_misses} / ${b.opponent_misses}</strong></div>
      </div>
    `;
  }

  function renderOfferChip(off) {
    if (!off) return '<span class="shop-offer empty">已空</span>';
    const meta = S().getItemMeta(off.id);
    const name = meta ? meta.zh : off.id;
    const thumb = meta ? S().thumbHtml(meta, "shop-chip-thumb") : "";
    return `
      <span class="shop-offer ${off.sale ? "sale" : ""} ${off.locked ? "locked" : ""}">
        ${thumb}
        <span class="shop-offer-name">${name}</span>
        <span class="shop-offer-price">${off.price}g</span>
        ${off.sale ? '<span class="shop-tag sale">半价</span>' : ""}
        ${off.locked ? '<span class="shop-tag lock">锁</span>' : ""}
      </span>
    `;
  }

  function renderActionPill(act) {
    if (act.type === "buy") {
      const m = S().getItemMeta(act.item_id);
      return `<div class="shop-act buy"><span class="act-badge">买</span>${m ? S().thumbHtml(m, "shop-act-thumb") : ""}<span>购买 <strong>${itemZh(act.item_id)}</strong></span><span class="act-gold neg">-${act.price}g</span><span class="act-rem">余${act.gold_after}g</span></div>`;
    }
    if (act.type === "reroll") {
      return `<div class="shop-act reroll"><span class="act-badge">刷</span><span>刷新商店</span><span class="act-gold neg">-${act.cost}g</span><span class="act-rem">余${act.gold_after}g</span></div>`;
    }
    if (act.type === "sell") {
      const m = S().getItemMeta(act.item_id);
      return `<div class="shop-act sell"><span class="act-badge">卖</span>${m ? S().thumbHtml(m, "shop-act-thumb") : ""}<span>出售 <strong>${itemZh(act.item_id)}</strong></span><span class="act-gold pos">+${act.gold_delta}g</span><span class="act-rem">余${act.gold_after}g</span></div>`;
    }
    if (act.type === "lock") {
      return `<div class="shop-act lock"><span class="act-badge">锁</span><span>${act.locked_after ? "锁定" : "解锁"} <strong>${itemZh(act.item_id)}</strong></span></div>`;
    }
    if (act.type === "craft") {
      const ings = [act.center_id, ...(act.ingredient_ids || [])].map(itemZh).join(" + ");
      return `<div class="shop-act craft"><span class="act-badge">合</span><span>${act.active_after ? "启用" : "取消"}合成: ${ings} → <strong>${itemZh(act.fused_id)}</strong></span></div>`;
    }
    if (act.type === "shop_mod") {
      return `<div class="shop-act mod"><span class="act-badge">效</span><span>${act.active_after ? "上阵" : "收起"}商店效果 <strong>${itemZh(act.item_id)}</strong></span></div>`;
    }
    if (act.type === "end_shop") {
      return `<div class="shop-act end"><span class="act-badge">战</span><span>结束购买进入战斗</span><span class="act-rem">余${act.gold_after}g</span></div>`;
    }
    return "";
  }

  function renderShopLog(rr) {
    el.shopGoldSummary.innerHTML = `
      <img class="gold-mini" src="/tiles/GoldCoin2.png" alt="金币" />
      <span>开局 ${rr.gold_start}g → 战前 ${rr.gold_end}g</span>
    `;
    const initOffers = (rr.shop_offers_initial || []).map(renderOfferChip).join("");
    const actsHtml = (rr.shop_actions || []).map(renderActionPill).join("");
    el.shopLogBody.innerHTML = `
      <div class="shop-section-label">${rr.special_shop === "subclass" ? "🌟 转职选择商店" : "初始商店货架"}</div>
      <div class="shop-offers-row">${initOffers}</div>
      <div class="shop-section-label">AI 操作流水 (${(rr.shop_actions || []).length} 步)</div>
      <div class="shop-actions-list">${actsHtml}</div>
    `;
  }

  function renderSelectedRound() {
    ensureBoardContexts();
    const run = state.activeRun;
    if (!run || !run.rounds || run.rounds.length === 0) {
      el.roundHeadline.textContent = "等待开始对战";
      el.playerBoardMeta.textContent = "--";
      el.oppBoardMeta.textContent = "--";
      el.oppTitle.textContent = "对手棋盘";
      el.oppRating.textContent = "";
      el.playerSubBadge.classList.add("hidden");
      S().renderBoardCtx(state.playerCtx, null);
      S().renderBoardCtx(state.oppCtx, null);
      el.playerOverflow.classList.add("hidden");
      el.oppOverflow.classList.add("hidden");
      el.battleBody.innerHTML = '<div class="inspector-empty">完成回合后显示双方剩余生命、护盾、伤害、治疗与战斗耗时</div>';
      el.shopGoldSummary.textContent = "--";
      el.shopLogBody.innerHTML = '<div class="inspector-empty">选择任意回合查看 AI 初始商店货架及买/刷/锁/卖/合成操作序列</div>';
      return;
    }

    const idx = Math.max(0, Math.min(run.rounds.length - 1, state.selectedRound - 1));
    state.selectedRound = idx + 1;
    const rr = run.rounds[idx];

    el.roundHeadline.innerHTML = `
      第 ${rr.round} 回合 ·
      <span class="${rr.won ? "txt-win" : "txt-loss"}">${rr.won ? "胜利 VICTORY" : "战败 DEFEAT"}</span>
      <span class="headline-sub">（胜场 ${rr.wins_after} · 生命 ${rr.hearts_after}/5${rr.survival_after ? " · 生存模式" : ""}）</span>
    `;

    if (rr.subclass) {
      el.playerSubBadge.textContent = formatSubclass(rr.subclass);
      el.playerSubBadge.classList.remove("hidden");
    } else {
      el.playerSubBadge.classList.add("hidden");
    }

    const pm = rr.player_board.metrics || {};
    el.playerBoardMeta.innerHTML = `
      <span class="meta-chip gold"><img src="/tiles/GoldCoin2.png" alt="g" />${rr.player_gold_value}g</span>
      <span class="meta-chip">覆盖 ${pm.bag_cells || 0}/63</span>
      <span class="meta-chip">桥接 ${pm.bridge_items || 0}</span>
      <span class="meta-chip">合成 ${rr.craft_sat}/${rr.craft_req}</span>
    `;

    const opp = rr.opponent || {};
    const om = rr.opponent_board.metrics || {};
    el.oppTitle.textContent = `对手：${formatChar(opp.character)}${opp.subclass ? ` · ${formatSubclass(opp.subclass)}` : ""}`;
    el.oppRating.textContent = opp.rating ? `积分 ${opp.rating}` : "";
    el.oppBoardMeta.innerHTML = `
      <span class="meta-chip gold"><img src="/tiles/GoldCoin2.png" alt="g" />${rr.opponent_gold_value}g</span>
      <span class="meta-chip">覆盖 ${om.bag_cells || 0}/63</span>
      <span class="meta-chip">桥接 ${om.bridge_items || 0}</span>
      <span class="meta-chip">HP ${opp.health_override || rr.battle.opponent_max_hp}</span>
    `;

    state.playerCtx.hoverIdx = null;
    state.playerCtx.pinnedIdx = null;
    state.oppCtx.hoverIdx = null;
    state.oppCtx.pinnedIdx = null;
    S().renderBoardCtx(state.playerCtx, rr.player_board);
    S().renderBoardCtx(state.oppCtx, rr.opponent_board);
    renderOverflow(el.playerOverflow, el.playerOverflowCount, el.playerOverflowList, rr.player_board.board);
    renderOverflow(el.oppOverflow, el.oppOverflowCount, el.oppOverflowList, rr.opponent_board.board);

    el.inspectorCard.innerHTML =
      '<div class="inspector-empty">悬停或点击任意棋盘上的物品 / 背包，查看联动星位、宝石与坐标</div>';
    renderBattleDetails(rr);
    renderShopLog(rr);
    renderRoundStrip();
  }

  function applyBoardViewMode(view) {
    state.boardView = view;
    el.boardsGrid.classList.remove("mode-dual", "mode-player", "mode-opponent");
    el.boardsGrid.classList.add(`mode-${view}`);
    el.playerCard.classList.toggle("hidden", view === "opponent");
    el.oppCard.classList.toggle("hidden", view === "player");
    for (const btn of el.boardViewTabs.querySelectorAll(".view-tab")) {
      btn.classList.toggle("active", btn.dataset.boardView === view);
    }
    if (S().getAppMode() === "buy") {
      S().renderBoardCtx(state.playerCtx, state.playerCtx?.solution || null);
      S().renderBoardCtx(state.oppCtx, state.oppCtx?.solution || null);
    }
  }

  function selectHistoryRun(runId) {
    const found = state.history.find((r) => r.id === runId);
    if (!found) return;
    state.activeRunId = found.id;
    state.activeRun = found;
    state.userPickedRound = false;
    state.selectedRound = found.rounds.length || 1;
    setStatus("done", `已载入历史 (${found.summary.wins}胜)`);
    renderHistoryList();
    renderRunHeader();
    renderSelectedRound();
  }

  async function runBuyMatch() {
    if (state.running) return;
    showError("");
    state.running = true;
    state.userPickedRound = false;
    state.selectedRound = 1;
    el.startBtn.disabled = true;
    el.startBtn.classList.add("solving");
    setStatus("solving", "启动对战中...");

    const tStart = performance.now();
    const timer = setInterval(() => {
      const sec = ((performance.now() - tStart) / 1000).toFixed(1);
      el.startBtnText.textContent = `对战中 ${sec}s`;
    }, 100);

    const tierId = el.tierSelect.value || state.selectedTier || "diamond";
    const seedVal = (el.seedInput.value || "").trim();

    try {
      const { resp: startResp, data: startData } = await S().fetchJsonWithRetry(
        "/api/buy_run_start",
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            tier: tierId,
            ckpt: el.ckptSelect.value,
            mode: el.modeSelect.value,
            rule_mode: el.ruleSelect.value,
            temperature: Number(el.tempSelect.value || 0),
            ...(seedVal ? { seed: seedVal } : {}),
          }),
        },
        { timeoutMs: 18000, maxRetries: 1, retryDelayMs: 800 }
      );

      if (!startResp.ok || !startData.job_id) {
        setStatus("err", "启动失败");
        showError(S().formatHttpErrorMessage(startResp.status, startData, "提交购买 AI 对战失败"));
        return;
      }

      const jobId = startData.job_id;
      const deadline = performance.now() + 180000;
      let lastRoundCount = 0;

      while (true) {
        if (performance.now() > deadline) {
          throw new Error("对战运行超时，请尝试切换到“极速”或“标准”模式。");
        }
        await S().sleepMs(450);
        const { resp: stResp, data: stData } = await S().fetchJsonWithTimeout(
          `/api/buy_run_status?id=${encodeURIComponent(jobId)}`,
          { cache: "no-store" },
          15000
        );
        if (!stResp.ok) {
          setStatus("err", "查询失败");
          showError(S().formatHttpErrorMessage(stResp.status, stData, "查询购买 AI 对战状态失败"));
          return;
        }
        if (stData.status === "error") {
          setStatus("err", "对战异常");
          showError(stData.error || "购买 AI 对战出错");
          return;
        }

        const roundsNow = stData.rounds || [];
        if (stData.summary && roundsNow.length > 0) {
          state.activeRunId = null;
          state.activeRun = {
            id: jobId,
            createdAt: Date.now(),
            summary: stData.summary,
            rounds: roundsNow,
          };
          if (roundsNow.length !== lastRoundCount) {
            lastRoundCount = roundsNow.length;
            if (!state.userPickedRound) {
              state.selectedRound = roundsNow.length;
            }
            renderRunHeader();
            renderSelectedRound();
          }
        }

        if (stData.status === "queued") {
          setStatus("solving", "排队中...");
        } else if (stData.status === "running") {
          const rTxt = roundsNow.length > 0 ? `已完成 ${roundsNow.length} 回合` : "加载环境/商店中";
          setStatus("solving", `AI 对战中 · ${rTxt} (${stData.elapsed_s}s)...`);
        } else if (stData.status === "done") {
          const finalRun = {
            id: `run_${Date.now()}_${stData.result.summary.seed}`,
            createdAt: Date.now(),
            summary: stData.result.summary,
            rounds: stData.result.rounds,
          };
          state.history.unshift(finalRun);
          if (state.history.length > MAX_HISTORY_RUNS) {
            state.history.length = MAX_HISTORY_RUNS;
          }
          saveHistoryToStorage();
          state.activeRunId = finalRun.id;
          state.activeRun = finalRun;
          if (!state.userPickedRound) {
            state.selectedRound = finalRun.rounds.length;
          }
          setStatus(
            "done",
            `对战结束 · ${finalRun.summary.wins}胜${finalRun.summary.losses}负 (${finalRun.summary.elapsed_s}s)`
          );
          renderHistoryList();
          renderRunHeader();
          renderSelectedRound();
          break;
        }
      }
    } catch (err) {
      setStatus("err", "请求失败");
      showError(`网络或服务错误：${err.message}`);
    } finally {
      clearInterval(timer);
      state.running = false;
      el.startBtn.disabled = false;
      el.startBtn.classList.remove("solving");
      el.startBtnText.textContent = "让 AI 打一局";
    }
  }

  function init(buyMeta) {
    state.meta = buyMeta || { tiers: [], modes: [], checkpoints: [] };
    loadHistoryFromStorage();

    el.tierSelect.innerHTML = (state.meta.tiers || [])
      .map((t) => `<option value="${t.id}">${t.zh} (${t.en})</option>`)
      .join("");
    setSelectedTier("diamond");

    const ckpts = state.meta.checkpoints || [];
    const defaultFam = ckpts.some((c) => c.family === "ladder_v3")
      ? "ladder_v3"
      : (ckpts.some((c) => c.family === "ladder_v2") ? "ladder_v2" : "all");
    setBuyFamily(defaultFam);

    el.modeSelect.innerHTML = (state.meta.modes || [])
      .map((m) => `<option value="${m.id}" title="${m.desc}">${m.zh}</option>`)
      .join("");

    renderHistoryList();
    if (state.history.length > 0) {
      selectHistoryRun(state.history[0].id);
    } else {
      renderRunHeader();
      renderRoundStrip();
    }

    el.tierSelect.addEventListener("change", () => setSelectedTier(el.tierSelect.value));
    if (el.familyTabs) {
      el.familyTabs.addEventListener("click", (ev) => {
        const btn = ev.target.closest(".family-tab");
        if (btn && !btn.disabled) setBuyFamily(btn.dataset.family);
      });
    }
    el.ckptSelect.addEventListener("change", () => {
      state.lastCkptByFamily[state.selectedFamily] = el.ckptSelect.value;
    });
    el.tierStrip.addEventListener("click", (ev) => {
      const btn = ev.target.closest(".tier-pill");
      if (btn) setSelectedTier(btn.dataset.tier);
    });
    el.startBtn.addEventListener("click", runBuyMatch);

    el.historyList.addEventListener("click", (ev) => {
      const card = ev.target.closest(".history-entry");
      if (card) selectHistoryRun(card.dataset.runId);
    });

    el.clearHistoryBtn.addEventListener("click", () => {
      state.history = [];
      saveHistoryToStorage();
      state.activeRunId = null;
      state.activeRun = null;
      setStatus("idle", "未运行");
      renderHistoryList();
      renderRunHeader();
      renderSelectedRound();
    });

    el.roundStrip.addEventListener("click", (ev) => {
      const btn = ev.target.closest(".round-slot[data-round]");
      if (!btn) return;
      state.userPickedRound = true;
      state.selectedRound = Number(btn.dataset.round);
      renderSelectedRound();
    });

    el.prevRoundBtn.addEventListener("click", () => {
      if (!state.activeRun || state.selectedRound <= 1) return;
      state.userPickedRound = true;
      state.selectedRound -= 1;
      renderSelectedRound();
    });

    el.nextRoundBtn.addEventListener("click", () => {
      if (!state.activeRun || state.selectedRound >= state.activeRun.rounds.length) return;
      state.userPickedRound = true;
      state.selectedRound += 1;
      renderSelectedRound();
    });

    el.boardViewTabs.addEventListener("click", (ev) => {
      const btn = ev.target.closest(".view-tab");
      if (btn) applyBoardViewMode(btn.dataset.boardView);
    });

    const redrawBoards = () => {
      if (!state.playerCtx || !state.oppCtx) return;
      S().renderBoardCtx(state.playerCtx, state.playerCtx.solution);
      S().renderBoardCtx(state.oppCtx, state.oppCtx.solution);
    };
    el.toggleBagBorders.addEventListener("change", redrawBoards);
    el.toggleAllStars.addEventListener("change", redrawBoards);
    el.toggleLabels.addEventListener("change", redrawBoards);

    document.addEventListener("keydown", (ev) => {
      if (S().getAppMode() !== "buy") return;
      if (document.activeElement === el.seedInput) return;
      if (!state.activeRun || !state.activeRun.rounds.length) return;
      if (ev.key === "ArrowLeft" && state.selectedRound > 1) {
        ev.preventDefault();
        state.userPickedRound = true;
        state.selectedRound -= 1;
        renderSelectedRound();
      } else if (ev.key === "ArrowRight" && state.selectedRound < state.activeRun.rounds.length) {
        ev.preventDefault();
        state.userPickedRound = true;
        state.selectedRound += 1;
        renderSelectedRound();
      }
    });

    document.addEventListener("click", (ev) => {
      if (S().getAppMode() !== "buy") return;
      if (!ev.target.closest("#buyPlayerStage") && state.playerCtx && state.playerCtx.pinnedIdx !== null) {
        state.playerCtx.pinnedIdx = null;
        S().renderBoardCtx(state.playerCtx, state.playerCtx.solution);
      }
      if (!ev.target.closest("#buyOppStage") && state.oppCtx && state.oppCtx.pinnedIdx !== null) {
        state.oppCtx.pinnedIdx = null;
        S().renderBoardCtx(state.oppCtx, state.oppCtx.solution);
      }
    });
  }

  function onShow() {
    ensureBoardContexts();
    renderSelectedRound();
  }

  function onResize() {
    if (S().getAppMode() !== "buy") return;
    ensureBoardContexts();
    S().renderBoardCtx(state.playerCtx, state.playerCtx.solution);
    S().renderBoardCtx(state.oppCtx, state.oppCtx.solution);
  }

  window.BPBBuyArena = { init, onShow, onResize };
})();
