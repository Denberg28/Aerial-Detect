/* Aerial Detect — Offline Tactical Console Client (Zero external dependencies) */
(function () {
  "use strict";

  let dragMode = "lock"; // "lock" | "exclusion"
  let dragging = false;
  let dragStart = null;
  let exclusionZones = [];

  const overlay = document.getElementById("overlayCanvas");
  const overlayCtx = overlay.getContext("2d");
  const specCanvas = document.getElementById("spectrumCanvas");
  const specCtx = specCanvas.getContext("2d");

  function setChip(id, label, state) {
    const el = document.getElementById(id);
    el.textContent = label;
    el.className = "chip";
    if (state === "OK") el.classList.add("ok");
    else if (state === "SIMULATED") el.classList.add("sim");
    else if (state === "DEGRADED" || state === "OFFLINE") el.classList.add("degraded");
  }

  function drawSpectrum(bins) {
    const w = specCanvas.width;
    const h = specCanvas.height;
    specCtx.fillStyle = "#080d14";
    specCtx.fillRect(0, 0, w, h);
    if (!bins || !bins.length) return;

    const barW = w / bins.length;
    for (let i = 0; i < bins.length; i++) {
      const val = Math.max(0, Math.min(1, bins[i]));
      const barH = val * (h - 14);
      specCtx.fillStyle = val > 0.72 ? "#ef4444" : val > 0.48 ? "#f59e0b" : "#38bdf8";
      specCtx.fillRect(i * barW + 2, h - barH - 4, Math.max(2, barW - 4), barH);
    }
  }

  function renderTelemetry(data) {
    const banner = document.getElementById("alertBanner");
    banner.textContent = `${data.alert_level} (${Math.round(data.threat_score * 100)}%) — ${data.reason}`;
    banner.className = `alert-banner alert-${data.alert_level}`;

    setChip("audioChip", `AUDIO: ${data.sensor_health.audio}`, data.sensor_health.audio);
    setChip("videoChip", `VIDEO: ${data.sensor_health.video}`, data.sensor_health.video);
    setChip("modeChip", `MODE: ${data.source_mode.toUpperCase()}`, "SIMULATED");

    const env = data.environment || {};
    document.getElementById("mAudioEnv").textContent = env.audio_status || "--";
    document.getElementById("mAmbientDb").textContent = `${env.ambient_dbfs ?? "--"} dBFS`;
    document.getElementById("mWindIdx").textContent = Number(env.wind_index ?? 0).toFixed(2);
    const horPct = Math.round(Number(env.horizon_ratio ?? 0.85) * 100);
    document.getElementById("mLighting").textContent = `${env.scene_lighting || "--"} (${horPct}%)`;
    document.getElementById("mShake").textContent = `${Number(env.camera_shake_px ?? 0).toFixed(1)} px`;
    document.getElementById("mClutter").textContent = Number(env.clutter_index ?? 0).toFixed(2);

    const perf = data.perf_ms || {};
    document.getElementById("perfReadout").textContent =
      `CPU: A ${Number(perf.audio ?? 0).toFixed(1)}ms | V ${Number(perf.video ?? 0).toFixed(1)}ms`;

    const ac = data.acoustic;
    if (ac) {
      document.getElementById("mMatchedProfile").textContent =
        ac.suppressed_by_ignore ? `IGNORED: ${ac.suppressed_by_ignore}` : (ac.matched_profile || "None");
      document.getElementById("mAcousticScore").textContent = Number(ac.score).toFixed(2);
      const dop = ac.doppler_trend && ac.doppler_trend !== "NONE" ? ` ${ac.doppler_trend}` : "";
      document.getElementById("mFundamental").textContent =
        ac.fundamental_hz > 0 ? `${ac.fundamental_hz.toFixed(1)} Hz${dop}` : "-- Hz";
      document.getElementById("mSnr").textContent =
        `${Number(ac.cepstrum_score ?? 0).toFixed(2)} | ${ac.snr_db.toFixed(1)} dB`;
      document.getElementById("mTier").textContent = ac.tier || "NONE";
      drawSpectrum(ac.spectrum_preview);
    }

    const tracks = data.tracks || [];
    document.getElementById("trackCount").textContent = `${data.active_track_count || 0} active`;
    const trackList = document.getElementById("trackList");
    if (!tracks.length) {
      trackList.innerHTML = '<div class="list-meta">No active visual tracks</div>';
    } else {
      trackList.innerHTML = tracks
        .map(
          (t) =>
            `<div class="list-row">
              <div><strong>${t.source === "MANUAL_LOCK" ? "LOCK" : "T" + t.id}</strong> [${t.state}] <span class="list-meta">${t.class_hint || ""}</span></div>
              <div class="list-meta">conf ${(t.confidence * 100).toFixed(0)}% | ncc ${t.ncc_score.toFixed(2)} | kin ${Number(t.kinematic_score ?? 0.5).toFixed(2)}</div>
            </div>`
        )
        .join("");
    }
  }

  async function refreshProfiles() {
    const res = await fetch("/api/profiles");
    const data = await res.json();
    const list = document.getElementById("profileList");
    if (!data.profiles.length) {
      list.innerHTML = '<div class="list-meta">No uploaded profiles yet.</div>';
      return;
    }
    list.innerHTML = "";
    for (const p of data.profiles) {
      const roleTag = (p.profile_role || "target").toUpperCase();
      const row = document.createElement("div");
      row.className = "list-row";
      row.innerHTML = `
        <div>
          <div><strong>${escapeHtml(p.name)}</strong> [${roleTag}] (${escapeHtml(p.drone_class)})</div>
          <div class="list-meta">f0=${p.fundamental_hz}Hz | ${p.duration_s}s | ${p.enabled ? "ENABLED" : "MUTED"}</div>
        </div>
        <div style="display:flex;gap:6px">
          <button type="button" data-toggle="${p.profile_id}" data-next="${!p.enabled}">${p.enabled ? "Mute" : "Enable"}</button>
          <button type="button" class="danger" data-del="${p.profile_id}">Del</button>
        </div>`;
      list.appendChild(row);
    }

    list.querySelectorAll("button[data-toggle]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        await fetch(`/api/profiles/${encodeURIComponent(btn.dataset.toggle)}`, {
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ enabled: btn.dataset.next === "true" }),
        });
        refreshProfiles();
      });
    });

    list.querySelectorAll("button[data-del]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        await fetch(`/api/profiles/${encodeURIComponent(btn.dataset.del)}`, { method: "DELETE" });
        refreshProfiles();
      });
    });
  }

  async function refreshEvents() {
    const res = await fetch("/api/events");
    const data = await res.json();
    const el = document.getElementById("eventList");
    if (!data.events.length) {
      el.innerHTML = '<div class="list-meta">No events recorded yet.</div>';
      return;
    }
    el.innerHTML = data.events
      .slice(0, 20)
      .map(
        (ev) =>
          `<div class="list-row">
            <div><strong>${escapeHtml(ev.kind)}</strong> — ${escapeHtml(ev.message)}</div>
            <div class="list-meta">${escapeHtml(ev.timestamp_utc.slice(11, 19))}</div>
          </div>`
      )
      .join("");
  }

  async function refreshExclusionZones() {
    const res = await fetch("/api/exclusion-zones");
    const data = await res.json();
    exclusionZones = data.zones || [];
  }

  function escapeHtml(str) {
    return String(str).replace(/[&<>"']/g, (m) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[m]));
  }

  // Interactive canvas drag for Click-to-Lock and Exclusion Zones
  function resizeOverlay() {
    overlay.width = overlay.clientWidth || 640;
    overlay.height = overlay.clientHeight || 360;
  }
  window.addEventListener("resize", resizeOverlay);
  resizeOverlay();

  function getNormPos(ev) {
    const rect = overlay.getBoundingClientRect();
    return {
      x: Math.max(0, Math.min(1, (ev.clientX - rect.left) / Math.max(1, rect.width))),
      y: Math.max(0, Math.min(1, (ev.clientY - rect.top) / Math.max(1, rect.height))),
    };
  }

  overlay.addEventListener("mousedown", (ev) => {
    resizeOverlay();
    dragging = true;
    dragStart = getNormPos(ev);
  });

  overlay.addEventListener("mousemove", (ev) => {
    if (!dragging || !dragStart) return;
    const cur = getNormPos(ev);
    overlayCtx.clearRect(0, 0, overlay.width, overlay.height);
    const x = Math.min(dragStart.x, cur.x) * overlay.width;
    const y = Math.min(dragStart.y, cur.y) * overlay.height;
    const w = Math.abs(cur.x - dragStart.x) * overlay.width;
    const h = Math.abs(cur.y - dragStart.y) * overlay.height;
    overlayCtx.strokeStyle = dragMode === "lock" ? "#22d3ee" : "#ef4444";
    overlayCtx.lineWidth = 2;
    overlayCtx.strokeRect(x, y, w, h);
  });

  overlay.addEventListener("mouseup", async (ev) => {
    if (!dragging || !dragStart) return;
    dragging = false;
    const end = getNormPos(ev);
    overlayCtx.clearRect(0, 0, overlay.width, overlay.height);

    const x = Math.min(dragStart.x, end.x);
    const y = Math.min(dragStart.y, end.y);
    const w = Math.max(0.03, Math.abs(end.x - dragStart.x));
    const h = Math.max(0.03, Math.abs(end.y - dragStart.y));

    if (dragMode === "lock") {
      await fetch("/api/lock", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ x, y, w, h }),
      });
    } else {
      exclusionZones.push({ x, y, w, h, label: `Z${exclusionZones.length + 1}` });
      await fetch("/api/exclusion-zones", {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ zones: exclusionZones }),
      });
    }
    refreshEvents();
  });

  // Control buttons
  document.getElementById("modeLockBtn").addEventListener("click", () => {
    dragMode = "lock";
    document.getElementById("modeLockBtn").classList.add("active");
    document.getElementById("modeExclBtn").classList.remove("active");
  });

  document.getElementById("modeExclBtn").addEventListener("click", () => {
    dragMode = "exclusion";
    document.getElementById("modeExclBtn").classList.add("active");
    document.getElementById("modeLockBtn").classList.remove("active");
  });

  document.getElementById("clearLockBtn").addEventListener("click", async () => {
    await fetch("/api/lock", { method: "DELETE" });
    refreshEvents();
  });

  document.getElementById("clearZonesBtn").addEventListener("click", async () => {
    exclusionZones = [];
    await fetch("/api/exclusion-zones", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ zones: [] }),
    });
    refreshEvents();
  });

  document.getElementById("calibrateBtn").addEventListener("click", async () => {
    await fetch("/api/calibrate/noise", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ duration_s: 3.0 }),
    });
    document.getElementById("uploadStatus").textContent = "Calibrating ambient noise floor for 3 seconds...";
    setTimeout(refreshEvents, 3300);
  });

  document.getElementById("applySourceBtn").addEventListener("click", async () => {
    const mode = document.getElementById("sourceSelect").value;
    await fetch("/api/source", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ source_mode: mode }),
    });
    refreshEvents();
  });

  document.getElementById("profileUploadForm").addEventListener("submit", async (ev) => {
    ev.preventDefault();
    const status = document.getElementById("uploadStatus");
    const fileInput = document.getElementById("profileFile");
    if (!fileInput.files.length) return;

    const form = new FormData();
    form.append("file", fileInput.files[0]);
    form.append("name", document.getElementById("profileName").value.trim());
    form.append("drone_class", document.getElementById("profileClass").value.trim() || "multirotor");
    form.append("profile_role", document.getElementById("profileRole").value || "target");

    status.textContent = "Extracting acoustic signature...";
    const res = await fetch("/api/profiles", { method: "POST", body: form });
    const body = await res.json();
    if (!res.ok) {
      status.textContent = `Upload error: ${body.detail || res.statusText}`;
      return;
    }
    status.textContent = `Saved profile '${body.profile.name}' (f0=${body.profile.fundamental_hz} Hz)`;
    document.getElementById("profileUploadForm").reset();
    refreshProfiles();
    refreshEvents();
  });

  // WebSocket live telemetry with automatic reconnect
  function connectWs() {
    const proto = location.protocol === "https:" ? "wss" : "ws";
    const ws = new WebSocket(`${proto}://${location.host}/ws/telemetry`);
    ws.onmessage = (ev) => {
      try {
        renderTelemetry(JSON.parse(ev.data));
      } catch (_err) {
        /* ignore malformed frame */
      }
    };
    ws.onclose = () => setTimeout(connectWs, 1500);
  }

  // Initial load
  fetch("/api/status")
    .then((r) => r.json())
    .then((s) => {
      document.getElementById("versionPill").textContent = `v${s.version}`;
      document.getElementById("sourceSelect").value = s.source_mode;
    })
    .catch(() => {});

  refreshProfiles();
  refreshExclusionZones();
  refreshEvents();
  setInterval(refreshEvents, 3500);
  connectWs();
})();
