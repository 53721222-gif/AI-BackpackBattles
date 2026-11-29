(() => {
  const ROWS = 7;
  const COLS = 9;

  const CATEGORY_GROUPS = [
    { id: "all", label: "全部", match: () => true },
    { id: "bag", label: "背包", match: (it) => it.is_bag },
    { id: "weapon", label: "武器", match: (it) => it.category === "weapon" },
    {
      id: "armor",
      label: "防具/盾",
      match: (it) => ["armor", "shield", "helmet", "gloves", "shoes"].includes(it.category),
    },
    { id: "food", label: "食物", match: (it) => it.category === "food" },
    { id: "potion", label: "魔药", match: (it) => it.category === "potion" },
    { id: "accessory", label: "饰品", match: (it) => it.category === "accessory" },
    { id: "gem", label: "宝石", match: (it) => it.category === "gem" },
    { id: "pet", label: "宠物", match: (it) => it.category === "pet" },
    { id: "card", label: "卡牌/棋", match: (it) => ["card", "chess"].includes(it.category) },
    { id: "magic", label: "书/法术", match: (it) => ["book", "spell"].includes(it.category) },
    { id: "skill", label: "技能", match: (it) => it.category === "skill" },
  ];

  const CATEGORY_ZH = {
    bag: "背包",
    weapon: "武器",
    armor: "护甲",
    shield: "盾牌",
    helmet: "头盔",
    gloves: "手套",
    shoes: "鞋子",
    food: "食物",
    potion: "魔药",
    accessory: "饰品",
    gem: "宝石",
    pet: "宠物",
    card: "卡牌",
    chess: "棋子",
    book: "魔法书",
    spell: "法术",
    skill: "技能",
  };

  const BAG_PALETTE = [
    "#f29f4b", "#5aa9e6", "#6bd97f", "#d67df5", "#ff7a90",
    "#64d2c3", "#e8d658", "#9f9cff", "#ff9a5a", "#78d9a8",
  ];

  const STAR_ASSETS = [
    { tile: "AffectedTile.png", icon: "GoldStar.png", name: "主星位" },
    { tile: "AffectedTile_secondary.png", icon: "SilverStar.png", name: "副星位" },
    { tile: "AffectedTile_tertiary.png", icon: "BronzeStar.png", name: "三阶星位" },
    { tile: "AffectedTile_lightning.png", icon: "Icon_Lightning.png", name: "充能路径" },
  ];

  const state = {
    catalog: [],
    byId: new Map(),
    characters: [],
    presets: [],
    inventory: new Map(), // id -> count
    selectedId: null,
    activeCategory: "all",
    searchQuery: "",
    filteredCatalog: [],
    solution: null, // response from /api/solve
    hoverIdx: null,
    pinnedIdx: null,
    solving: false,
    cellPx: 64,
    padPx: 26,
    useAvif: false,
    atlas: { cols: 24, rows: 22, url: "/static/thumbs_atlas.png" },
  };

  function detectAvifSupport() {
    return new Promise((resolve) => {
      let settled = false;
      const done = (ok) => {
        if (!settled) {
          settled = true;
          resolve(ok);
        }
      };
      const timer = setTimeout(() => done(false), 400);
      const img = new Image();
      img.onload = () => {
        clearTimeout(timer);
        done(img.width > 0 && img.height > 0);
      };
      img.onerror = () => {
        clearTimeout(timer);
        done(false);
      };
      // Tiny valid 1x1 AVIF image
      img.src = "data:image/avif;base64,AAAAIGZ0eXBhdmlmAAAAAGF2aWZtaWYxbWlhZk1BMUIAAADybWV0YQAAAAAAAAAoaGRscgAAAAAAAAAAcGljdAAAAAAAAAAAAAAAAGxpYmF2aWYAAAAADnBpdG0AAAAAAAEAAAAeaWxvYwAAAABEAAABAAEAAAABAAABGgAAAB0AAAAoaWluZgAAAAAAAQAAABppbmZlAgAAAAABAABhdjAxQ29sb3IAAAAAamlwcnAAAABLaXBjbwAAABRpc3BlAAAAAAAAAAEAAAABAAAAEHBpeGkAAAAAAwgICAAAAAxhdjFDgQ0MAAAAABNjb2xybmNseAACAAIABoAAAAAXaXBtYQAAAAAAAAABAAEEAQKDBAAAACVtZGF0EgAKBzgv//8AAQAA8A==";
    });
  }

  function tileUrl(pngName) {
    if (state.useAvif) {
      return `/tiles_avif/${pngName.replace(/\.png$/i, ".avif")}`;
    }
    return `/tiles/${pngName}`;
  }

  function spriteUrl(meta) {
    return state.useAvif && meta.sprite_avif ? meta.sprite_avif : meta.sprite;
  }

  function thumbHtml(meta, cls) {
    const idx = meta.atlas_idx;
    if (typeof idx === "number" && idx >= 0 && state.atlas.cols > 1 && state.atlas.rows > 1) {
      const col = idx % state.atlas.cols;
      const row = Math.floor(idx / state.atlas.cols);
      const px = ((col / (state.atlas.cols - 1)) * 100).toFixed(4);
      const py = ((row / (state.atlas.rows - 1)) * 100).toFixed(4);
      return `<span class="atlas-thumb ${cls}" style="--ap:${px}% ${py}%" role="img" aria-label="${meta.zh}"></span>`;
    }
    return `<img class="${cls}" src="${spriteUrl(meta)}" alt="${meta.zh}" loading="lazy" />`;
  }

  // DOM refs
  const el = {
    charSelect: document.getElementById("charSelect"),
    roundSelect: document.getElementById("roundSelect"),
    budgetSelect: document.getElementById("budgetSelect"),
    presetSelect: document.getElementById("presetSelect"),
    solveBtn: document.getElementById("solveBtn"),
    solveBtnText: document.getElementById("solveBtnText"),
    boardStatusBadge: document.getElementById("boardStatusBadge"),
    errorBanner: document.getElementById("errorBanner"),
    boardFrame: document.getElementById("boardFrame"),
    boardStage: document.getElementById("boardStage"),
    layerBase: document.getElementById("layerBase"),
    layerBags: document.getElementById("layerBags"),
    layerSlots: document.getElementById("layerSlots"),
    layerBagBorders: document.getElementById("layerBagBorders"),
    layerItems: document.getElementById("layerItems"),
    layerStars: document.getElementById("layerStars"),
    layerLabels: document.getElementById("layerLabels"),
    layerHitbox: document.getElementById("layerHitbox"),
    toggleBagBorders: document.getElementById("toggleBagBorders"),
    toggleAllStars: document.getElementById("toggleAllStars"),
    toggleLabels: document.getElementById("toggleLabels"),
    mWinRate: document.getElementById("mWinRate"),
    mMargin: document.getElementById("mMargin"),
    mCoverage: document.getElementById("mCoverage"),
    mBridges: document.getElementById("mBridges"),
    mStars: document.getElementById("mStars"),
    mSims: document.getElementById("mSims"),
    inspectorCard: document.getElementById("inspectorCard"),
    overflowCard: document.getElementById("overflowCard"),
    overflowCount: document.getElementById("overflowCount"),
    overflowList: document.getElementById("overflowList"),
    catalogCount: document.getElementById("catalogCount"),
    searchInput: document.getElementById("searchInput"),
    clearSearchBtn: document.getElementById("clearSearchBtn"),
    categoryTabs: document.getElementById("categoryTabs"),
    selectedInfo: document.getElementById("selectedInfo"),
    selectedQty: document.getElementById("selectedQty"),
    btnMinus: document.getElementById("btnMinus"),
    btnPlus: document.getElementById("btnPlus"),
    catalogList: document.getElementById("catalogList"),
    bagSummary: document.getElementById("bagSummary"),
    bagLimitWarn: document.getElementById("bagLimitWarn"),
    storageBagsList: document.getElementById("storageBagsList"),
    itemSummary: document.getElementById("itemSummary"),
    storageItemsList: document.getElementById("storageItemsList"),
    clearAllBtn: document.getElementById("clearAllBtn"),
  };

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
    el.boardStatusBadge.className = `status-pill ${kind}`;
    el.boardStatusBadge.textContent = text;
  }

  function computeBoardSize() {
    const leftPane = document.querySelector(".left-pane");
    const availW = Math.max(420, (leftPane ? leftPane.clientWidth : 660) - 44);
    const cellFromW = Math.floor(availW / (COLS + 0.9));
    const availH = Math.max(360, window.innerHeight - 330);
    const cellFromH = Math.floor(availH / (ROWS + 0.9));
    const cell = Math.max(44, Math.min(78, Math.min(cellFromW, cellFromH)));
    state.cellPx = cell;
    state.padPx = Math.round(cell * 0.4);
  }

  function itemOccSet(meta, at, rotDeg) {
    const rot = ((rotDeg || 0) % 360 + 360) % 360;
    const rotInfo = meta.rotations[String(rot)] || meta.rotations["0"];
    const r0 = at[0];
    const c0 = at[1];
    return rotInfo.occ.map(([dr, dc]) => [r0 + dr, c0 + dc]);
  }

  function createSpriteImg(meta, at, rotDeg, extraClass) {
    const cell = state.cellPx;
    const pad = state.padPx;
    const scale = cell / 80.0;
    const rot = ((rotDeg || 0) % 360 + 360) % 360;
    const rotInfo = meta.rotations[String(rot)] || meta.rotations["0"];

    const originBoardX = pad + (at[1] * 80 + rotInfo.origin_off[0]) * scale;
    const originBoardY = pad + (at[0] * 80 + rotInfo.origin_off[1]) * scale;
    const ox = meta.origin_px[0] * scale;
    const oy = meta.origin_px[1] * scale;
    const w = meta.img_w * scale;
    const h = meta.img_h * scale;

    const img = document.createElement("img");
    img.src = spriteUrl(meta);
    img.onerror = () => {
      if (img.src !== new URL(meta.sprite, window.location.origin).href) {
        img.src = meta.sprite;
      }
    };
    img.alt = meta.zh;
    img.draggable = false;
    img.className = `sprite-node ${extraClass}`;
    img.style.left = `${originBoardX - ox}px`;
    img.style.top = `${originBoardY - oy}px`;
    img.style.width = `${w}px`;
    img.style.height = `${h}px`;
    img.style.transformOrigin = `${ox}px ${oy}px`;
    img.style.transform = `rotate(${rot}deg)`;
    return img;
  }

  function renderBaseLayer() {
    const cell = state.cellPx;
    const pad = state.padPx;
    const stageW = COLS * cell + pad * 2;
    const stageH = ROWS * cell + pad * 2;

    el.boardStage.style.width = `${stageW}px`;
    el.boardStage.style.height = `${stageH}px`;

    el.layerBase.innerHTML = "";
    const frag = document.createDocumentFragment();
    for (let r = 0; r < ROWS; r++) {
      for (let c = 0; c < COLS; c++) {
        const img = document.createElement("img");
        img.src = tileUrl("PotentialSpace.png");
        img.className = "grid-tile";
        img.draggable = false;
        img.style.left = `${pad + c * cell}px`;
        img.style.top = `${pad + r * cell}px`;
        img.style.width = `${cell}px`;
        img.style.height = `${cell}px`;
        frag.appendChild(img);
      }
    }
    el.layerBase.appendChild(frag);
  }

  function renderBoard() {
    computeBoardSize();
    renderBaseLayer();

    el.layerBags.innerHTML = "";
    el.layerSlots.innerHTML = "";
    el.layerBagBorders.innerHTML = "";
    el.layerItems.innerHTML = "";
    el.layerStars.innerHTML = "";
    el.layerLabels.innerHTML = "";
    el.layerHitbox.innerHTML = "";

    const sol = state.solution;
    if (!sol || !sol.board) {
      renderInspector(null);
      return;
    }

    const cell = state.cellPx;
    const pad = state.padPx;
    const entries = sol.board.items || [];

    // Grid occupancy maps
    const bagGrid = Array.from({ length: ROWS }, () => Array(COLS).fill(-1));
    const itemGrid = Array.from({ length: ROWS }, () => Array(COLS).fill(-1));
    const placedBags = [];
    const placedItems = [];

    entries.forEach((entry, idx) => {
      if (entry.storage || !entry.at) return;
      const meta = state.byId.get(entry.id);
      if (!meta) return;
      const cells = itemOccSet(meta, entry.at, entry.r || 0);
      if (meta.is_bag) {
        placedBags.push({ entry, idx, meta, cells });
        for (const [rr, cc] of cells) {
          if (rr >= 0 && rr < ROWS && cc >= 0 && cc < COLS) {
            bagGrid[rr][cc] = idx;
          }
        }
      } else {
        placedItems.push({ entry, idx, meta, cells });
        for (const [rr, cc] of cells) {
          if (rr >= 0 && rr < ROWS && cc >= 0 && cc < COLS) {
            itemGrid[rr][cc] = idx;
          }
        }
      }
    });

    const activeIdx = state.pinnedIdx !== null ? state.pinnedIdx : state.hoverIdx;

    // Layer 2: Bags sorted by Bag.gd::getBagLayerPriority
    placedBags.sort((a, b) => (a.meta.bag_priority - b.meta.bag_priority) || (a.idx - b.idx));
    const bagFrag = document.createDocumentFragment();
    for (const b of placedBags) {
      const cls = b.idx === activeIdx ? "bag-sprite active-highlight" : "bag-sprite";
      bagFrag.appendChild(createSpriteImg(b.meta, b.entry.at, b.entry.r || 0, cls));
    }
    el.layerBags.appendChild(bagFrag);

    // Layer 3: Slot / FilledSlot tiles over bag cells
    const slotFrag = document.createDocumentFragment();
    for (let r = 0; r < ROWS; r++) {
      for (let c = 0; c < COLS; c++) {
        if (bagGrid[r][c] < 0) continue;
        const img = document.createElement("img");
        img.src = tileUrl(itemGrid[r][c] >= 0 ? "FilledSlot.png" : "Slot.png");
        img.className = "grid-tile";
        img.draggable = false;
        img.style.left = `${pad + c * cell}px`;
        img.style.top = `${pad + r * cell}px`;
        img.style.width = `${cell}px`;
        img.style.height = `${cell}px`;
        slotFrag.appendChild(img);
      }
    }
    el.layerSlots.appendChild(slotFrag);

    // Layer 3.5: Optional outer perimeter border per bag
    if (el.toggleBagBorders.checked) {
      const borderFrag = document.createDocumentFragment();
      placedBags.forEach((b, bi) => {
        const color = BAG_PALETTE[bi % BAG_PALETTE.length];
        for (const [rr, cc] of b.cells) {
          if (rr < 0 || rr >= ROWS || cc < 0 || cc >= COLS) continue;
          const div = document.createElement("div");
          div.className = "bag-border-cell";
          div.style.left = `${pad + cc * cell}px`;
          div.style.top = `${pad + rr * cell}px`;
          div.style.width = `${cell}px`;
          div.style.height = `${cell}px`;
          const topOut = rr === 0 || bagGrid[rr - 1][cc] !== b.idx;
          const botOut = rr === ROWS - 1 || bagGrid[rr + 1][cc] !== b.idx;
          const leftOut = cc === 0 || bagGrid[rr][cc - 1] !== b.idx;
          const rightOut = cc === COLS - 1 || bagGrid[rr][cc + 1] !== b.idx;
          div.style.borderTop = topOut ? `2px solid ${color}` : "none";
          div.style.borderBottom = botOut ? `2px solid ${color}` : "none";
          div.style.borderLeft = leftOut ? `2px solid ${color}` : "none";
          div.style.borderRight = rightOut ? `2px solid ${color}` : "none";
          div.style.opacity = b.idx === activeIdx ? "0.95" : "0.62";
          borderFrag.appendChild(div);
        }
      });
      el.layerBagBorders.appendChild(borderFrag);
    }

    // Layer 4: Regular item sprites
    const itemFrag = document.createDocumentFragment();
    for (const it of placedItems) {
      const cls = it.idx === activeIdx ? "item-sprite active-highlight" : "item-sprite";
      itemFrag.appendChild(createSpriteImg(it.meta, it.entry.at, it.entry.r || 0, cls));
    }
    el.layerItems.appendChild(itemFrag);

    // Layer 5: Stars / Active highlight
    renderStarsAndHighlights(entries, activeIdx, itemGrid);

    // Layer 6: Optional Chinese item labels
    if (el.toggleLabels.checked) {
      const lblFrag = document.createDocumentFragment();
      for (const it of placedItems) {
        const sumR = it.cells.reduce((acc, p) => acc + p[0], 0) / it.cells.length;
        const sumC = it.cells.reduce((acc, p) => acc + p[1], 0) / it.cells.length;
        const tag = document.createElement("div");
        tag.className = "item-label-tag";
        tag.textContent = it.meta.zh;
        tag.style.left = `${pad + (sumC + 0.5) * cell}px`;
        tag.style.top = `${pad + (sumR + 0.5) * cell}px`;
        lblFrag.appendChild(tag);
      }
      el.layerLabels.appendChild(lblFrag);
    }

    // Layer 7: Interactive grid cell hitboxes
    const hitFrag = document.createDocumentFragment();
    for (let r = 0; r < ROWS; r++) {
      for (let c = 0; c < COLS; c++) {
        const targetIdx = itemGrid[r][c] >= 0 ? itemGrid[r][c] : bagGrid[r][c];
        if (targetIdx < 0) continue;
        const box = document.createElement("div");
        box.className = "hitbox-cell";
        box.style.left = `${pad + c * cell}px`;
        box.style.top = `${pad + r * cell}px`;
        box.style.width = `${cell}px`;
        box.style.height = `${cell}px`;
        box.addEventListener("mouseenter", () => {
          if (state.hoverIdx !== targetIdx) {
            state.hoverIdx = targetIdx;
            if (state.pinnedIdx === null) {
              updateOverlayOnly(entries, targetIdx, itemGrid);
            }
          }
        });
        box.addEventListener("click", (ev) => {
          ev.stopPropagation();
          state.pinnedIdx = state.pinnedIdx === targetIdx ? null : targetIdx;
          const idxNow = state.pinnedIdx !== null ? state.pinnedIdx : state.hoverIdx;
          updateOverlayOnly(entries, idxNow, itemGrid);
        });
        hitFrag.appendChild(box);
      }
    }
    el.layerHitbox.onmouseleave = () => {
      state.hoverIdx = null;
      if (state.pinnedIdx === null) {
        updateOverlayOnly(entries, null, itemGrid);
      }
    };
    el.layerHitbox.appendChild(hitFrag);

    renderInspector(activeIdx);
  }

  function updateOverlayOnly(entries, activeIdx, itemGrid) {
    renderStarsAndHighlights(entries, activeIdx, itemGrid);
    renderInspector(activeIdx);
  }

  function renderStarsAndHighlights(entries, activeIdx, itemGrid) {
    const sol = state.solution;
    el.layerStars.innerHTML = "";
    if (!sol) return;

    const cell = state.cellPx;
    const pad = state.padPx;
    const frag = document.createDocumentFragment();

    // Index compatible star hits: src -> Set("r,c,color")
    const compatHitsBySrc = new Map();
    for (const sh of sol.star_hits || []) {
      if (!sh.compat) continue;
      if (!compatHitsBySrc.has(sh.src)) compatHitsBySrc.set(sh.src, new Set());
      compatHitsBySrc.get(sh.src).add(`${sh.dst}:${sh.color}`);
    }

    const drawItemStars = (entryIdx, onlyCompat) => {
      const entry = entries[entryIdx];
      if (!entry || !entry.at) return;
      const meta = state.byId.get(entry.id);
      if (!meta) return;
      const rot = ((entry.r || 0) % 360 + 360) % 360;
      const rotInfo = meta.rotations[String(rot)] || meta.rotations["0"];
      const hitSet = compatHitsBySrc.get(entryIdx) || new Set();

      rotInfo.aff.forEach((cells, ci) => {
        const asset = STAR_ASSETS[ci];
        for (const [dr, dc] of cells) {
          const rr = entry.at[0] + dr;
          const cc = entry.at[1] + dc;
          if (rr < 0 || rr >= ROWS || cc < 0 || cc >= COLS) continue;
          const dstIdx = itemGrid[rr][cc];
          const isHit = dstIdx >= 0 && hitSet.has(`${dstIdx}:${ci}`);
          if (onlyCompat && !isHit) continue;

          const wrap = document.createElement("div");
          wrap.className = `star-overlay ${isHit ? "hit" : "dim"}`;
          wrap.style.left = `${pad + cc * cell}px`;
          wrap.style.top = `${pad + rr * cell}px`;
          wrap.style.width = `${cell}px`;
          wrap.style.height = `${cell}px`;

          const bg = document.createElement("img");
          bg.src = tileUrl(asset.tile);
          bg.className = "aff-bg";
          wrap.appendChild(bg);

          const st = document.createElement("img");
          st.src = tileUrl(asset.icon);
          st.className = "aff-star";
          wrap.appendChild(st);

          frag.appendChild(wrap);
        }
      });
    };

    if (el.toggleAllStars.checked) {
      entries.forEach((e, idx) => {
        if (!e.storage && e.at) drawItemStars(idx, true);
      });
    }

    if (activeIdx !== null && entries[activeIdx] && entries[activeIdx].at) {
      const entry = entries[activeIdx];
      const meta = state.byId.get(entry.id);
      if (meta) {
        for (const [rr, cc] of itemOccSet(meta, entry.at, entry.r || 0)) {
          if (rr < 0 || rr >= ROWS || cc < 0 || cc >= COLS) continue;
          const hl = document.createElement("div");
          hl.className = "cell-highlight";
          hl.style.left = `${pad + cc * cell}px`;
          hl.style.top = `${pad + rr * cell}px`;
          hl.style.width = `${cell}px`;
          hl.style.height = `${cell}px`;
          frag.appendChild(hl);
        }
        drawItemStars(activeIdx, false);
      }
    }

    el.layerStars.appendChild(frag);
  }

  function renderInspector(activeIdx) {
    const sol = state.solution;
    if (!sol || activeIdx === null || !sol.board.items[activeIdx]) {
      el.inspectorCard.innerHTML =
        '<div class="inspector-empty">悬停或点击棋盘上的物品 / 背包，可查看坐标、旋转方向、跨袋与星位联动详情</div>';
      return;
    }

    const entry = sol.board.items[activeIdx];
    const meta = state.byId.get(entry.id);
    if (!meta) return;

    const rot = ((entry.r || 0) % 360 + 360) % 360;
    const bagList = (sol.bag_overlaps && sol.bag_overlaps[String(activeIdx)]) || [];
    const starHitsOut = (sol.star_hits || []).filter((s) => s.src === activeIdx && s.compat);
    const starHitsIn = (sol.star_hits || []).filter((s) => s.dst === activeIdx && s.compat);

    const tags = [
      `<span class="meta-tag">${meta.is_bag ? "背包" : (CATEGORY_ZH[meta.category] || meta.category)} · ${meta.size}格</span>`,
      `<span class="meta-tag">坐标: 行 ${entry.at[0]}, 列 ${entry.at[1]}</span>`,
      `<span class="meta-tag">方向: ${rot}°</span>`,
    ];

    (entry.gems || []).forEach((gem, index) => {
      const detail = gem ? (state.byId.get(gem)?.zh || gem) : "空";
      tags.push(`<span class="meta-tag">宝石槽 ${index + 1} · ${detail}</span>`);
    });

    if (bagList.length >= 2) {
      const names = bagList.map((b) => b.bag_zh + (b.compat ? "★" : "")).join(" + ");
      tags.push(`<span class="meta-tag bridge">跨袋桥接 ×${bagList.length}: ${names}</span>`);
    } else if (bagList.length === 1) {
      tags.push(`<span class="meta-tag">所在袋: ${bagList[0].bag_zh}${bagList[0].compat ? " (生效)" : ""}</span>`);
    }

    if (starHitsOut.length > 0) {
      const targets = starHitsOut.map((s) => {
        const dstE = sol.board.items[s.dst];
        const dstMeta = dstE ? state.byId.get(dstE.id) : null;
        return dstMeta ? dstMeta.zh : (dstE ? dstE.id : "?");
      });
      tags.push(`<span class="meta-tag star">加成目标 (${targets.length}): ${targets.join("、")}</span>`);
    }

    if (starHitsIn.length > 0) {
      const sources = starHitsIn.map((s) => {
        const srcE = sol.board.items[s.src];
        const srcMeta = srcE ? state.byId.get(srcE.id) : null;
        return srcMeta ? srcMeta.zh : (srcE ? srcE.id : "?");
      });
      tags.push(`<span class="meta-tag star">受到增益 (${sources.length}): ${sources.join("、")}</span>`);
    }

    const pinHint = state.pinnedIdx === activeIdx ? "（已锁定，再次点击取消）" : "（点击可锁定显示）";

    el.inspectorCard.innerHTML = `
      ${thumbHtml(meta, "inspector-thumb")}
      <div class="inspector-body">
        <div class="inspector-head">
          <span class="rarity-dot rarity-${meta.rarity}"></span>
          <span class="inspector-zh">${meta.zh}</span>
          <span class="inspector-en">${meta.en} ${pinHint}</span>
        </div>
        <div class="inspector-meta">${tags.join("")}</div>
      </div>
    `;
  }

  function renderMetricsAndOverflow() {
    const sol = state.solution;
    if (!sol) {
      el.mWinRate.textContent = "--";
      el.mMargin.textContent = "--";
      el.mCoverage.textContent = "--";
      el.mBridges.textContent = "--";
      el.mStars.textContent = "--";
      el.mSims.textContent = "--";
      el.overflowCard.classList.add("hidden");
      return;
    }

    const m = sol.metrics;
    el.mWinRate.textContent = m.eval_count > 0 ? `${(m.win_rate * 100).toFixed(1)}%` : "待复核";
    el.mMargin.textContent = m.eval_count > 0 ? `${m.mean_margin >= 0 ? "+" : ""}${(m.mean_margin * 100).toFixed(1)}%` : "—";
    el.mCoverage.textContent = `${m.bag_cells} / 63 格`;
    el.mBridges.textContent = `${m.bridge_items} 件`;
    el.mStars.textContent = `${m.compat_stars} / ${m.total_stars}`;
    el.mSims.textContent = `${m.total_sims} 场 · ${m.elapsed_s}s`;

    const storage = [
      ...(sol.board.storage || []),
      ...(sol.board.gem_pool || []).map((id) => ({ id, looseGem: true })),
    ];
    if (storage.length > 0) {
      el.overflowCard.classList.remove("hidden");
      el.overflowCount.textContent = `${storage.length} 件`;
      el.overflowList.innerHTML = storage
        .map((st) => {
          const meta = state.byId.get(st.id);
          if (!meta) return `<span class="overflow-chip">${st.id}</span>`;
          return `<span class="overflow-chip">${thumbHtml(meta, "overflow-chip-thumb")}${meta.zh} (${st.looseGem ? "未镶嵌" : `${meta.size}格`})</span>`;
        })
        .join("");
    } else {
      el.overflowCard.classList.add("hidden");
      el.overflowList.innerHTML = "";
    }
  }

  // Right Pane Logic
  function getQty(id) {
    return state.inventory.get(id) || 0;
  }

  function changeQty(id, delta) {
    if (!id || !state.byId.has(id)) return;
    const next = Math.max(0, getQty(id) + delta);
    if (next === 0) {
      state.inventory.delete(id);
    } else {
      state.inventory.set(id, next);
    }
    renderSelectedBar();
    renderCatalogList();
    renderStorage();
  }

  function selectItem(id) {
    state.selectedId = id;
    renderSelectedBar();
    renderCatalogList();
    renderStorage();
  }

  function renderCategoryTabs() {
    el.categoryTabs.innerHTML = CATEGORY_GROUPS.map((g) => {
      const cls = g.id === state.activeCategory ? "cat-tab active" : "cat-tab";
      return `<button class="${cls}" data-cat="${g.id}">${g.label}</button>`;
    }).join("");

    el.categoryTabs.querySelectorAll(".cat-tab").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.activeCategory = btn.dataset.cat;
        renderCategoryTabs();
        applyCatalogFilter();
      });
    });
  }

  function applyCatalogFilter() {
    const grp = CATEGORY_GROUPS.find((g) => g.id === state.activeCategory) || CATEGORY_GROUPS[0];
    const q = state.searchQuery.trim().toLowerCase();
    const terms = q ? q.split(/\s+/).filter(Boolean) : [];

    state.filteredCatalog = state.catalog.filter((it) => {
      if (!grp.match(it)) return false;
      if (terms.length === 0) return true;
      const hay = `${it.zh} ${it.en} ${it.id} ${(it.aliases || []).join(" ")}`.toLowerCase();
      return terms.every((t) => hay.includes(t));
    });

    el.catalogCount.textContent = `(${state.filteredCatalog.length} / ${state.catalog.length})`;
    renderCatalogList();
  }

  function renderSelectedBar() {
    const id = state.selectedId;
    const meta = id ? state.byId.get(id) : null;
    if (!meta) {
      el.selectedInfo.innerHTML =
        '<span class="selected-placeholder">请在下方列表中点击选中一个物品或背包</span>';
      el.selectedQty.textContent = "0";
      el.btnMinus.disabled = true;
      el.btnPlus.disabled = true;
      return;
    }

    const qty = getQty(id);
    const kindLabel = meta.is_bag ? `背包 · ${meta.size}格` : `${CATEGORY_ZH[meta.category] || meta.category} · ${meta.size}格`;
    el.selectedInfo.innerHTML = `
      ${thumbHtml(meta, "selected-thumb")}
      <div class="selected-names">
        <div class="selected-zh">${meta.zh} <span class="badge-size">${kindLabel}</span></div>
        <div class="selected-en">${meta.en}</div>
      </div>
    `;
    el.selectedQty.textContent = String(qty);
    el.btnMinus.disabled = qty <= 0;
    el.btnPlus.disabled = false;
  }

  function renderCatalogList() {
    if (state.filteredCatalog.length === 0) {
      el.catalogList.innerHTML = '<div class="storage-empty">没有找到匹配的物品或背包</div>';
      return;
    }

    const frag = document.createDocumentFragment();
    for (const it of state.filteredCatalog) {
      const row = document.createElement("div");
      const qty = getQty(it.id);
      row.className = "cat-row" + (state.selectedId === it.id ? " selected" : "");
      row.dataset.id = it.id;

      const kindTag = it.is_bag
        ? `<span class="badge-bag">背包 ${it.size}格</span>`
        : `<span class="badge-size">${CATEGORY_ZH[it.category] || it.category} ${it.size}格</span>`;
      const qtyPill = qty > 0 ? `<span class="row-qty-pill">×${qty}</span>` : "";

      row.innerHTML = `
        ${thumbHtml(it, "cat-row-thumb")}
        <div class="cat-row-main">
          <div class="cat-row-title">
            <span class="rarity-dot rarity-${it.rarity}"></span>
            <span class="cat-row-zh">${it.zh}</span>
            ${kindTag}
          </div>
          <div class="cat-row-en">${it.en}</div>
        </div>
        ${qtyPill}
      `;

      row.addEventListener("click", () => selectItem(it.id));
      row.addEventListener("dblclick", () => {
        selectItem(it.id);
        changeQty(it.id, 1);
      });
      frag.appendChild(row);
    }

    el.catalogList.innerHTML = "";
    el.catalogList.appendChild(frag);
  }

  function renderStorage() {
    const bags = [];
    const items = [];
    let bagKinds = 0;
    let bagCount = 0;
    let bagCells = 0;
    let itemKinds = 0;
    let itemCount = 0;
    let itemCells = 0;

    for (const [id, qty] of state.inventory.entries()) {
      if (qty <= 0) continue;
      const meta = state.byId.get(id);
      if (!meta) continue;
      if (meta.is_bag) {
        bagKinds++;
        bagCount += qty;
        bagCells += meta.size * qty;
        bags.push({ meta, qty });
      } else {
        itemKinds++;
        itemCount += qty;
        itemCells += meta.size * qty;
        items.push({ meta, qty });
      }
    }

    bags.sort((a, b) => a.meta.zh.localeCompare(b.meta.zh, "zh-CN"));
    items.sort((a, b) => a.meta.zh.localeCompare(b.meta.zh, "zh-CN"));

    el.bagSummary.textContent = `${bagKinds} 种 · ${bagCount} 个 · ${bagCells}/63 格`;
    el.bagSummary.className = "group-summary" + (bagCells > 63 ? " over" : bagCells === 62 ? " warn" : "");

    if (bagCells > 63) {
      el.bagLimitWarn.textContent = `⚠ 背包总格数 ${bagCells} 超过 63 格上限，请减少部分背包`;
      el.bagLimitWarn.className = "parity-warn over";
    } else if (bagCells === 62) {
      el.bagLimitWarn.textContent = "提示：62 格为偶数，补 1 个奇数格袋（如 1 格守护钱包）可拼满 63 格";
      el.bagLimitWarn.className = "parity-warn";
    } else if (itemCells > bagCells && itemCount > 0) {
      el.bagLimitWarn.textContent = `提示：物品共占 ${itemCells} 格 > 背包 ${bagCells} 格，多余物品会放入储物箱`;
      el.bagLimitWarn.className = "parity-warn";
    } else {
      el.bagLimitWarn.className = "parity-warn hidden";
    }

    el.itemSummary.textContent = `${itemKinds} 种 · ${itemCount} 件 · 占 ${itemCells} 格`;

    const buildRows = (list, emptyMsg) => {
      if (list.length === 0) {
        return `<div class="storage-empty">${emptyMsg}</div>`;
      }
      return "";
    };

    const renderListInto = (container, list, emptyMsg) => {
      container.innerHTML = buildRows(list, emptyMsg);
      if (list.length === 0) return;
      const frag = document.createDocumentFragment();
      for (const { meta, qty } of list) {
        const row = document.createElement("div");
        row.className = "sto-row" + (state.selectedId === meta.id ? " selected" : "");
        row.innerHTML = `
          ${thumbHtml(meta, "sto-thumb")}
          <div class="sto-names">
            <div class="sto-zh">${meta.zh}</div>
            <div class="sto-sub">${meta.en} · ${meta.size}格</div>
          </div>
          <div class="sto-controls">
            <button class="mini-btn" data-op="dec" title="减少">−</button>
            <span class="sto-qty">×${qty}</span>
            <button class="mini-btn" data-op="inc" title="增加">+</button>
          </div>
        `;
        row.addEventListener("click", (ev) => {
          const btn = ev.target.closest("button[data-op]");
          if (btn) {
            ev.stopPropagation();
            selectItem(meta.id);
            changeQty(meta.id, btn.dataset.op === "inc" ? 1 : -1);
            return;
          }
          selectItem(meta.id);
        });
        frag.appendChild(row);
      }
      container.appendChild(frag);
    };

    renderListInto(el.storageBagsList, bags, "尚未添加背包");
    renderListInto(el.storageItemsList, items, "尚未添加物品");
  }

  function loadPreset(presetId) {
    const preset = state.presets.find((p) => p.id === presetId);
    if (!preset) return;
    state.inventory.clear();
    for (const row of preset.items) {
      if (state.byId.has(row.id) && row.count > 0) {
        state.inventory.set(row.id, (state.inventory.get(row.id) || 0) + row.count);
      }
    }
    el.charSelect.value = preset.character;
    el.roundSelect.value = String(preset.round);
    if (!state.selectedId && preset.items.length > 0) {
      state.selectedId = preset.items[0].id;
    }
    showError("");
    renderSelectedBar();
    renderCatalogList();
    renderStorage();
  }

  const TRANSIENT_GATEWAY_CODES = new Set([502, 503, 504]);

  function formatHttpErrorMessage(status, data, fallbackPrefix) {
    if (TRANSIENT_GATEWAY_CODES.has(status)) {
      return `公网隧道网关异常 (HTTP ${status})：免费隧道可能正在限流，或旧临时域名已自动轮换（约每 15 分钟更换一次），请刷新页面或确认最新公网地址。`;
    }
    return (data && data.error) || `${fallbackPrefix} (HTTP ${status})`;
  }

  async function fetchJsonWithTimeout(url, options, timeoutMs) {
    const ctrl = new AbortController();
    const tid = setTimeout(() => ctrl.abort(), timeoutMs);
    try {
      const resp = await fetch(url, { ...(options || {}), signal: ctrl.signal });
      const text = await resp.text();
      let data = null;
      try {
        data = text ? JSON.parse(text) : {};
      } catch (_e) {
        data = { error: formatHttpErrorMessage(resp.status, null, "服务端返回非 JSON 响应") };
      }
      return { resp, data };
    } finally {
      clearTimeout(tid);
    }
  }

  function sleepMs(ms) {
    return new Promise((resolve) => setTimeout(resolve, ms));
  }

  async function fetchJsonWithRetry(url, options, { timeoutMs = 18000, maxRetries = 2, retryDelayMs = 1200 } = {}) {
    let lastErr = null;
    for (let attempt = 0; attempt <= maxRetries; attempt++) {
      try {
        const res = await fetchJsonWithTimeout(url, options, timeoutMs);
        if (!TRANSIENT_GATEWAY_CODES.has(res.resp.status) || attempt === maxRetries) {
          return res;
        }
      } catch (err) {
        lastErr = err;
        if (attempt === maxRetries) throw err;
      }
      await sleepMs(retryDelayMs * (attempt + 1));
    }
    throw lastErr || new Error("请求失败");
  }

  async function runSolve() {
    if (state.solving) return;
    showError("");

    const itemsPayload = [];
    const gemPool = [];
    for (const [id, count] of state.inventory.entries()) {
      if (count <= 0) continue;
      if (state.byId.get(id)?.category === "gem") {
        for (let n = 0; n < count; n++) gemPool.push(id);
      } else {
        itemsPayload.push({ id, count });
      }
    }
    if (itemsPayload.length === 0) {
      showError("请先在右侧添加至少一个背包或物品，然后再点击“生成摆盘”。");
      return;
    }

    state.solving = true;
    state.pinnedIdx = null;
    state.hoverIdx = null;
    el.solveBtn.disabled = true;
    el.solveBtn.classList.add("solving");
    setStatus("solving", "提交摆盘任务...");

    const budgetSec = Number(el.budgetSelect.value) || 10;
    let phaseLabel = "摆盘中";
    const tStart = performance.now();
    const timer = setInterval(() => {
      const sec = ((performance.now() - tStart) / 1000).toFixed(1);
      el.solveBtnText.textContent = `${phaseLabel} ${sec}s`;
    }, 100);

    try {
      const { resp: startResp, data: startData } = await fetchJsonWithRetry(
        "/api/solve_start",
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            character: el.charSelect.value,
            round: Number(el.roundSelect.value),
            budget_s: budgetSec,
            items: itemsPayload,
            ...(gemPool.length ? { gem_pool: gemPool } : {}),
          }),
        },
        { timeoutMs: 18000, maxRetries: 2, retryDelayMs: 1200 }
      );

      if (!startResp.ok || !startData.job_id) {
        setStatus("err", "摆盘失败");
        showError(formatHttpErrorMessage(startResp.status, startData, "提交摆盘失败"));
        return;
      }

      const jobId = startData.job_id;
      const deadline = performance.now() + (budgetSec + 60) * 1000;
      let transientErrors = 0;
      let solutionData = null;

      while (true) {
        if (performance.now() > deadline) {
          throw new Error("摆盘轮询超时，请重试或适当缩短思考时间。");
        }
        await sleepMs(700);

        let stResp;
        let stData;
        try {
          const r = await fetchJsonWithTimeout(
            `/api/solve_status?id=${encodeURIComponent(jobId)}`,
            { cache: "no-store" },
            12000
          );
          stResp = r.resp;
          stData = r.data;
        } catch (pollErr) {
          transientErrors++;
          if (transientErrors >= 6) {
            throw new Error(`轮询结果连续失败：${pollErr.message}`);
          }
          phaseLabel = "重连中";
          setStatus("solving", `网络波动重连中 (${transientErrors}/6)...`);
          continue;
        }

        if (TRANSIENT_GATEWAY_CODES.has(stResp.status)) {
          transientErrors++;
          if (transientErrors >= 6) {
            setStatus("err", "隧道异常");
            showError(formatHttpErrorMessage(stResp.status, stData, "查询摆盘状态失败"));
            return;
          }
          phaseLabel = "重连中";
          setStatus("solving", `隧道网关波动 (${stResp.status})，正在重试 (${transientErrors}/6)...`);
          continue;
        }

        transientErrors = 0;

        if (!stResp.ok) {
          setStatus("err", "摆盘失败");
          showError(formatHttpErrorMessage(stResp.status, stData, "查询摆盘状态失败"));
          return;
        }

        if (stData.status === "queued") {
          phaseLabel = "排队中";
          setStatus("solving", "任务排队中...");
        } else if (stData.status === "running") {
          phaseLabel = "摆盘中";
          setStatus("solving", `AI 求解中 (${stData.elapsed_s}s / ${stData.budget_s}s)...`);
        } else if (stData.status === "error") {
          setStatus("err", "摆盘失败");
          showError(stData.error || "生成摆盘失败");
          return;
        } else if (stData.status === "done") {
          solutionData = stData.result;
          break;
        }
      }

      state.solution = solutionData;
      setStatus("done", solutionData.valid ? "合法摆盘已生成" : "存在告警");
      if (!solutionData.valid && solutionData.errors && solutionData.errors.length) {
        showError("布局校验警告：" + solutionData.errors.join("；"));
      }
      renderBoard();
      renderMetricsAndOverflow();
    } catch (err) {
      setStatus("err", "请求失败");
      const msg = err && err.name === "AbortError" ? "网络请求超时（可能公网隧道波动），请重试。" : err.message;
      showError(`网络或服务错误：${msg}`);
    } finally {
      clearInterval(timer);
      state.solving = false;
      el.solveBtn.disabled = false;
      el.solveBtn.classList.remove("solving");
      el.solveBtnText.textContent = "生成摆盘";
    }
  }

  async function init() {
    // Populate rounds 1..18
    for (let r = 1; r <= 18; r++) {
      const opt = document.createElement("option");
      opt.value = String(r);
      opt.textContent = `第 ${r} 回合`;
      if (r === 10) opt.selected = true;
      el.roundSelect.appendChild(opt);
    }

    renderCategoryTabs();
    computeBoardSize();

    const [avifOk, catalogRes] = await Promise.all([
      detectAvifSupport(),
      fetchJsonWithRetry("/api/catalog", {}, { timeoutMs: 30000, maxRetries: 2, retryDelayMs: 1500 }),
    ]);
    state.useAvif = Boolean(avifOk);

    if (!catalogRes.resp.ok) {
      showError(formatHttpErrorMessage(catalogRes.resp.status, catalogRes.data, "加载图鉴目录失败，请刷新重试"));
      renderBaseLayer();
      return;
    }

    const data = catalogRes.data;
    if (data.model_version) {
      const badge = document.getElementById("brandBadge");
      const sub = document.getElementById("brandSub");
      if (badge) badge.textContent = data.model_version;
      if (sub) {
        const ckpts = [data.surrogate_ckpt, data.policy_ckpt].filter(Boolean).join(" + ");
        sub.textContent = ckpts
          ? `基于 ${data.model_version} 模型 (1.1.9b) · ${ckpts}`
          : `基于 ${data.model_version} 模型 (1.1.9b) · Surrogate + Policy + LNS + CRN`;
      }
      document.title = `《背包乱斗》AI 摆盘可视化工具 (${data.model_version})`;
    }
    if (data.atlas) {
      const atlasUrl = state.useAvif && data.atlas.url ? data.atlas.url : data.atlas.png_url || data.atlas.url;
      state.atlas = {
        cols: data.atlas.cols || 24,
        rows: data.atlas.rows || 22,
        url: atlasUrl,
      };
      document.documentElement.style.setProperty("--atlas-url", `url("${atlasUrl}")`);
      document.documentElement.style.setProperty(
        "--atlas-bg-size",
        `${state.atlas.cols * 100}% ${state.atlas.rows * 100}%`
      );
    }

    renderBaseLayer();
    state.catalog = data.items || [];
    state.byId = new Map(state.catalog.map((it) => [it.id, it]));
    state.characters = data.characters || [];
    state.presets = data.presets || [];

    if (typeof data.max_budget_s === "number") {
      const opts = Array.from(el.budgetSelect.options);
      opts.forEach((o) => {
        if (Number(o.value) > data.max_budget_s) o.disabled = true;
      });
      if (Number(el.budgetSelect.value) > data.max_budget_s) {
        const best = opts.filter((o) => !o.disabled).pop();
        if (best) el.budgetSelect.value = best.value;
      }
    }

    el.charSelect.innerHTML = state.characters
      .map((c) => `<option value="${c.id}">${c.zh} (${c.id})</option>`)
      .join("");

    for (const p of state.presets) {
      const opt = document.createElement("option");
      opt.value = p.id;
      opt.textContent = p.name;
      el.presetSelect.appendChild(opt);
    }

    // Default select first bag
    if (state.catalog.length > 0) {
      state.selectedId = state.catalog[0].id;
    }

    applyCatalogFilter();
    renderSelectedBar();
    renderStorage();

    // Events
    el.searchInput.addEventListener("input", () => {
      state.searchQuery = el.searchInput.value;
      el.clearSearchBtn.classList.toggle("hidden", !state.searchQuery);
      applyCatalogFilter();
    });

    el.clearSearchBtn.addEventListener("click", () => {
      state.searchQuery = "";
      el.searchInput.value = "";
      el.clearSearchBtn.classList.add("hidden");
      applyCatalogFilter();
      el.searchInput.focus();
    });

    el.btnPlus.addEventListener("click", () => changeQty(state.selectedId, 1));
    el.btnMinus.addEventListener("click", () => changeQty(state.selectedId, -1));

    el.clearAllBtn.addEventListener("click", () => {
      state.inventory.clear();
      el.presetSelect.value = "";
      renderSelectedBar();
      renderCatalogList();
      renderStorage();
    });

    el.presetSelect.addEventListener("change", () => {
      if (el.presetSelect.value) {
        loadPreset(el.presetSelect.value);
      }
    });

    el.solveBtn.addEventListener("click", runSolve);

    el.toggleBagBorders.addEventListener("change", renderBoard);
    el.toggleAllStars.addEventListener("change", renderBoard);
    el.toggleLabels.addEventListener("change", renderBoard);

    document.addEventListener("click", (ev) => {
      if (!ev.target.closest("#boardStage") && state.pinnedIdx !== null) {
        state.pinnedIdx = null;
        renderBoard();
      }
    });

    document.addEventListener("keydown", (ev) => {
      if (document.activeElement === el.searchInput) return;
      if (ev.key === "+" || ev.key === "=") {
        if (state.selectedId) {
          ev.preventDefault();
          changeQty(state.selectedId, 1);
        }
      } else if (ev.key === "-" || ev.key === "_") {
        if (state.selectedId) {
          ev.preventDefault();
          changeQty(state.selectedId, -1);
        }
      } else if (ev.key === "ArrowDown" || ev.key === "ArrowUp") {
        if (state.filteredCatalog.length === 0) return;
        ev.preventDefault();
        const curIdx = state.filteredCatalog.findIndex((x) => x.id === state.selectedId);
        const step = ev.key === "ArrowDown" ? 1 : -1;
        const nextIdx = curIdx < 0
          ? 0
          : Math.max(0, Math.min(state.filteredCatalog.length - 1, curIdx + step));
        selectItem(state.filteredCatalog[nextIdx].id);
        const rowEl = el.catalogList.querySelector(`.cat-row[data-id="${CSS.escape(state.selectedId)}"]`);
        if (rowEl) rowEl.scrollIntoView({ block: "nearest" });
      }
    });

    let resizeTimer = null;
    window.addEventListener("resize", () => {
      clearTimeout(resizeTimer);
      resizeTimer = setTimeout(renderBoard, 80);
    });
  }

  init().catch((err) => {
    showError(`初始化失败：${err.message}`);
  });
})();
