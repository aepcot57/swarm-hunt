/* Swarm Hunt — Zero-Dependency Interactive 3D mmCIF Pocket Viewer (CSP 'self' safe)
 * Parses real Boltz-2 / RCSB mmCIF `_atom_site` records and renders:
 *   - Protein chain A backbone C-alpha trace (depth-cued ribbon)
 *   - Binding-pocket protein residues within 5.5 A of ligand
 *   - Co-folded ligand heavy atoms (CPK colors) + distance-inferred covalent bonds
 *   - Polar H-bond contacts (<= 3.5 A between ligand N/O/F/S and pocket N/O/S)
 * Supports mouse/touch 3D rotation, scroll zoom, pocket-focus toggle, and smooth auto-spin.
 */
(function () {
  "use strict";

  const CPK = {
    C: "#525a66",
    N: "#2563eb",
    O: "#dc2626",
    S: "#d97706",
    F: "#16a34a",
    CL: "#15803d",
    BR: "#991b1b",
    I: "#7c3aed",
    P: "#ea580c",
    DEFAULT: "#64748b",
  };

  function tokenizeCifLine(line) {
    const out = [];
    let i = 0;
    const n = line.length;
    while (i < n) {
      while (i < n && (line[i] === " " || line[i] === "\t")) i++;
      if (i >= n) break;
      if (line[i] === "'" || line[i] === '"') {
        const q = line[i++];
        const start = i;
        while (i < n && line[i] !== q) i++;
        out.push(line.slice(start, i));
        i++;
      } else {
        const start = i;
        while (i < n && line[i] !== " " && line[i] !== "\t") i++;
        out.push(line.slice(start, i));
      }
    }
    return out;
  }

  function parseMmCif(text) {
    const lines = text.split(/\r?\n/);
    const cols = [];
    let inLoop = false;
    let readingAtoms = false;
    const caAtoms = [];
    const proteinHeavy = [];
    const ligandAtoms = [];

    const colIdx = {};
    for (let i = 0; i < lines.length; i++) {
      const s = lines[i].trim();
      if (!s || s.startsWith("#")) {
        if (readingAtoms && s.startsWith("#")) {
          readingAtoms = false;
          inLoop = false;
        }
        continue;
      }
      if (s === "loop_") {
        inLoop = true;
        readingAtoms = false;
        cols.length = 0;
        continue;
      }
      if (inLoop && s.startsWith("_atom_site.")) {
        colIdx[s] = cols.length;
        cols.push(s);
        readingAtoms = true;
        continue;
      }
      if (readingAtoms && s.startsWith("_")) {
        readingAtoms = false;
        inLoop = false;
        continue;
      }
      if (!readingAtoms) continue;

      const tok = tokenizeCifLine(s);
      if (tok.length < cols.length) continue;

      const group = tok[colIdx["_atom_site.group_PDB"]] || "ATOM";
      const atomName = tok[colIdx["_atom_site.label_atom_id"]] || tok[colIdx["_atom_site.auth_atom_id"]] || "";
      const compId = tok[colIdx["_atom_site.label_comp_id"]] || "";
      const chain = tok[colIdx["_atom_site.auth_asym_id"]] || tok[colIdx["_atom_site.label_asym_id"]] || "A";
      const seqId = tok[colIdx["_atom_site.auth_seq_id"]] || tok[colIdx["_atom_site.label_seq_id"]] || "";
      const elem = (tok[colIdx["_atom_site.type_symbol"]] || atomName.replace(/[^A-Za-z]/g, "").slice(0, 1) || "C").toUpperCase();
      if (elem === "H") continue;

      const x = parseFloat(tok[colIdx["_atom_site.Cartn_x"]]);
      const y = parseFloat(tok[colIdx["_atom_site.Cartn_y"]]);
      const z = parseFloat(tok[colIdx["_atom_site.Cartn_z"]]);
      if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) continue;

      const atom = { x, y, z, elem, atomName, compId, chain, seqId, group };
      if (group === "HETATM" || chain === "B") {
        ligandAtoms.push(atom);
      } else {
        proteinHeavy.push(atom);
        if (atomName === "CA") caAtoms.push(atom);
      }
    }

    // Center coordinates around ligand centroid (or protein centroid if apo)
    const refSet = ligandAtoms.length ? ligandAtoms : caAtoms;
    let cx = 0, cy = 0, cz = 0;
    for (const a of refSet) { cx += a.x; cy += a.y; cz += a.z; }
    const denom = Math.max(1, refSet.length);
    cx /= denom; cy /= denom; cz /= denom;

    const shift = (a) => ({ ...a, x: a.x - cx, y: a.y - cy, z: a.z - cz });
    const lig = ligandAtoms.map(shift);
    const ca = caAtoms.map(shift);
    const prot = proteinHeavy.map(shift);

    // Find pocket residues within 5.5 A of any ligand atom and polar contacts <= 3.5 A
    const pocketResKeys = new Set();
    const hbonds = [];
    for (const p of prot) {
      for (const l of lig) {
        const d2 = (p.x - l.x) ** 2 + (p.y - l.y) ** 2 + (p.z - l.z) ** 2;
        if (d2 <= 30.25) {
          pocketResKeys.add(`${p.chain}:${p.seqId}`);
          if (
            d2 <= 12.25 &&
            (p.elem === "N" || p.elem === "O" || p.elem === "S") &&
            (l.elem === "N" || l.elem === "O" || l.elem === "F" || l.elem === "S")
          ) {
            hbonds.push({ a: l, b: p, dist: Math.sqrt(d2) });
          }
        }
      }
    }
    const pocketAtoms = prot.filter((p) => pocketResKeys.has(`${p.chain}:${p.seqId}`));

    // Infer covalent ligand bonds (0.8 A .. 1.95 A)
    const ligBonds = [];
    for (let i = 0; i < lig.length; i++) {
      for (let j = i + 1; j < lig.length; j++) {
        const d2 = (lig[i].x - lig[j].x) ** 2 + (lig[i].y - lig[j].y) ** 2 + (lig[i].z - lig[j].z) ** 2;
        if (d2 >= 0.64 && d2 <= 3.85) ligBonds.push([i, j]);
      }
    }

    // Deduplicate h-bonds per residue (keep shortest)
    const bestHb = new Map();
    for (const h of hbonds) {
      const k = `${h.b.compId}${h.b.seqId}`;
      if (!bestHb.has(k) || h.dist < bestHb.get(k).dist) bestHb.set(k, h);
    }

    return {
      ca,
      ligand: lig,
      ligBonds,
      pocketAtoms,
      pocketResidueCount: pocketResKeys.size,
      hbonds: Array.from(bestHb.values()),
    };
  }

  class Mol3DViewer {
    constructor(canvas) {
      this.canvas = canvas;
      this.ctx = canvas.getContext("2d");
      this.model = null;
      this.rotX = 0.35;
      this.rotY = 0.65;
      this.zoom = 18.0;
      this.pocketFocus = true;
      this.autoSpin = true;
      this.dragging = false;
      this.lastX = 0;
      this.lastY = 0;
      this._raf = null;
      this._bindEvents();
      this._tick();
    }

    _bindEvents() {
      const c = this.canvas;
      c.addEventListener("pointerdown", (e) => {
        this.dragging = true;
        this.autoSpin = false;
        this.lastX = e.clientX;
        this.lastY = e.clientY;
        c.setPointerCapture(e.pointerId);
      });
      c.addEventListener("pointermove", (e) => {
        if (!this.dragging) return;
        const dx = e.clientX - this.lastX;
        const dy = e.clientY - this.lastY;
        this.lastX = e.clientX;
        this.lastY = e.clientY;
        this.rotY += dx * 0.008;
        this.rotX += dy * 0.008;
      });
      const stop = () => { this.dragging = false; };
      c.addEventListener("pointerup", stop);
      c.addEventListener("pointercancel", stop);
      c.addEventListener("wheel", (e) => {
        e.preventDefault();
        const factor = e.deltaY > 0 ? 0.9 : 1.11;
        this.zoom = Math.max(5.0, Math.min(48.0, this.zoom * factor));
      }, { passive: false });
    }

    loadCifText(text) {
      this.model = parseMmCif(text);
      this.resetView();
      return this.model;
    }

    resetView() {
      this.rotX = 0.35;
      this.rotY = 0.65;
      this.zoom = this.pocketFocus ? 19.5 : 8.5;
    }

    setPocketFocus(on) {
      this.pocketFocus = Boolean(on);
      this.zoom = this.pocketFocus ? 19.5 : 8.5;
    }

    setAutoSpin(on) {
      this.autoSpin = Boolean(on);
    }

    _project(p, w, h) {
      const cy = Math.cos(this.rotY), sy = Math.sin(this.rotY);
      const cx = Math.cos(this.rotX), sx = Math.sin(this.rotX);
      const x1 = p.x * cy + p.z * sy;
      const z1 = -p.x * sy + p.z * cy;
      const y2 = p.y * cx - z1 * sx;
      const z2 = p.y * sx + z1 * cx;
      const persp = 110 / (110 + z2);
      return {
        sx: w * 0.5 + x1 * this.zoom * persp,
        sy: h * 0.5 - y2 * this.zoom * persp,
        z: z2,
        scale: persp,
      };
    }

    _render() {
      const c = this.canvas;
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const w = c.clientWidth || 640;
      const h = c.clientHeight || 380;
      if (c.width !== Math.round(w * dpr) || c.height !== Math.round(h * dpr)) {
        c.width = Math.round(w * dpr);
        c.height = Math.round(h * dpr);
      }
      const ctx = this.ctx;
      ctx.save();
      ctx.scale(dpr, dpr);

      // Subtle laboratory slate backdrop
      const grad = ctx.createRadialGradient(w * 0.5, h * 0.45, 20, w * 0.5, h * 0.5, Math.max(w, h) * 0.72);
      grad.addColorStop(0, "#172033");
      grad.addColorStop(1, "#0b1120");
      ctx.fillStyle = grad;
      ctx.fillRect(0, 0, w, h);

      if (!this.model) {
        ctx.fillStyle = "#94a3b8";
        ctx.font = "14px system-ui, sans-serif";
        ctx.textAlign = "center";
        ctx.fillText("Select a Boltz-2 GPU hit to inspect its 3D co-folded complex", w * 0.5, h * 0.5);
        ctx.restore();
        return;
      }

      const m = this.model;
      const caProj = m.ca.map((a) => this._project(a, w, h));

      // 1. Protein C-alpha backbone trace
      ctx.lineCap = "round";
      ctx.lineJoin = "round";
      for (let i = 1; i < caProj.length; i++) {
        const a = m.ca[i - 1], b = m.ca[i];
        const dist2 = (a.x - b.x) ** 2 + (a.y - b.y) ** 2 + (a.z - b.z) ** 2;
        if (dist2 > 22) continue;
        const p1 = caProj[i - 1], p2 = caProj[i];
        const depth = Math.max(0.15, Math.min(0.92, 0.55 - ((p1.z + p2.z) * 0.5) / 55));
        ctx.strokeStyle = `rgba(148, 163, 184, ${(this.pocketFocus ? depth * 0.45 : depth * 0.78).toFixed(2)})`;
        ctx.lineWidth = Math.max(1.2, (this.pocketFocus ? 2.4 : 2.8) * p1.scale);
        ctx.beginPath();
        ctx.moveTo(p1.sx, p1.sy);
        ctx.lineTo(p2.sx, p2.sy);
        ctx.stroke();
      }

      // 2. Pocket side-chain/heavy atoms within 5.5 A
      for (const a of m.pocketAtoms) {
        const p = this._project(a, w, h);
        const r = Math.max(1.8, 3.0 * p.scale * (this.zoom / 18));
        ctx.fillStyle = a.elem === "N" ? "rgba(96,165,250,0.48)" : a.elem === "O" ? "rgba(248,113,113,0.48)" : "rgba(203,213,225,0.28)";
        ctx.beginPath();
        ctx.arc(p.sx, p.sy, r, 0, Math.PI * 2);
        ctx.fill();
      }

      // 3. Polar H-bond dashed lines (<= 3.5 A); defer label rendering until after ligand so labels sit cleanly on top
      const pendingLabels = [];
      ctx.save();
      ctx.setLineDash([4, 3]);
      ctx.strokeStyle = "#38bdf8";
      ctx.lineWidth = 1.6;
      for (const hb of m.hbonds) {
        const p1 = this._project(hb.a, w, h);
        const p2 = this._project(hb.b, w, h);
        ctx.beginPath();
        ctx.moveTo(p1.sx, p1.sy);
        ctx.lineTo(p2.sx, p2.sy);
        ctx.stroke();
        pendingLabels.push({
          anchorX: p2.sx,
          anchorY: p2.sy,
          text: `${hb.b.compId}${hb.b.seqId} (${hb.dist.toFixed(1)}A)`,
        });
      }
      ctx.restore();

      // 4. Ligand bonds + depth-sorted CPK atoms
      const ligProj = m.ligand.map((a, idx) => ({ ...this._project(a, w, h), atom: a, idx }));
      ctx.strokeStyle = "#e2e8f0";
      ctx.lineWidth = Math.max(2.0, 2.8 * (this.zoom / 18));
      for (const [i, j] of m.ligBonds) {
        ctx.beginPath();
        ctx.moveTo(ligProj[i].sx, ligProj[i].sy);
        ctx.lineTo(ligProj[j].sx, ligProj[j].sy);
        ctx.stroke();
      }

      const sortedLig = ligProj.slice().sort((a, b) => b.z - a.z);
      for (const item of sortedLig) {
        const baseR = item.atom.elem === "C" ? 5.2 : 6.0;
        const r = Math.max(3.0, baseR * item.scale * (this.zoom / 18));
        ctx.fillStyle = CPK[item.atom.elem] || CPK.DEFAULT;
        ctx.beginPath();
        ctx.arc(item.sx, item.sy, r, 0, Math.PI * 2);
        ctx.fill();
        ctx.strokeStyle = "rgba(255,255,255,0.45)";
        ctx.lineWidth = 1;
        ctx.stroke();
      }

      // 5. Screen-space collision-resolved residue labels (pushed radially off ligand & de-overlapped)
      if (pendingLabels.length) {
        ctx.save();
        ctx.font = "600 11px ui-monospace, monospace";
        const cx = ligProj.length ? ligProj.reduce((s, p) => s + p.sx, 0) / ligProj.length : w / 2;
        const cy = ligProj.length ? ligProj.reduce((s, p) => s + p.sy, 0) / ligProj.length : h / 2;
        const padX = 5;
        const boxH = 16;
        const placed = pendingLabels.map((lbl) => {
          const dx = lbl.anchorX - cx;
          const dy = lbl.anchorY - cy;
          const len = Math.hypot(dx, dy) || 1;
          const tw = ctx.measureText(lbl.text).width;
          const bw = tw + padX * 2;
          let lx = lbl.anchorX + (dx / len) * 22 - (dx < 0 ? bw : 0);
          let ly = lbl.anchorY + (dy / len) * 18 - boxH / 2;
          lx = Math.max(8, Math.min(w - bw - 8, lx));
          ly = Math.max(8, Math.min(h - boxH - 28, ly));
          return { ...lbl, x: lx, y: ly, w: bw, h: boxH };
        });
        placed.sort((a, b) => a.y - b.y);
        for (let i = 0; i < placed.length; i++) {
          for (let j = 0; j < i; j++) {
            const a = placed[i];
            const b = placed[j];
            const overlapX = a.x < b.x + b.w + 4 && a.x + a.w + 4 > b.x;
            const overlapY = a.y < b.y + b.h + 3 && a.y + a.h + 3 > b.y;
            if (overlapX && overlapY) {
              a.y = Math.min(h - a.h - 28, b.y + b.h + 4);
            }
          }
        }
        for (const box of placed) {
          const nearX = Math.max(box.x, Math.min(box.anchorX, box.x + box.w));
          const nearY = Math.max(box.y, Math.min(box.anchorY, box.y + box.h));
          if (Math.hypot(nearX - box.anchorX, nearY - box.anchorY) > 6) {
            ctx.strokeStyle = "rgba(186,230,253,0.55)";
            ctx.lineWidth = 1;
            ctx.beginPath();
            ctx.moveTo(box.anchorX, box.anchorY);
            ctx.lineTo(nearX, nearY);
            ctx.stroke();
          }
          ctx.fillStyle = "rgba(15, 23, 42, 0.84)";
          ctx.strokeStyle = "rgba(56, 189, 248, 0.45)";
          ctx.lineWidth = 1;
          ctx.fillRect(box.x, box.y, box.w, box.h);
          ctx.strokeRect(box.x, box.y, box.w, box.h);
          ctx.fillStyle = "#bae6fd";
          ctx.fillText(box.text, box.x + padX, box.y + 12);
        }
        ctx.restore();
      }

      // Legend overlay
      ctx.fillStyle = "rgba(226,232,240,0.85)";
      ctx.font = "11px ui-monospace, monospace";
      ctx.fillText(
        `Drag to rotate · Scroll to zoom · ${m.ca.length} aa backbone · ${m.ligand.length} ligand heavy atoms · ${m.pocketResidueCount} pocket res · ${m.hbonds.length} polar H-bonds`,
        12,
        h - 12
      );
      ctx.restore();
    }

    _tick() {
      if (this.autoSpin && !this.dragging && this.model) {
        this.rotY += 0.0045;
      }
      this._render();
      this._raf = window.requestAnimationFrame(() => this._tick());
    }
  }

  window.SwarmMol3DViewer = Mol3DViewer;
})();
