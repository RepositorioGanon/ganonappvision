"""HTML/JS del panel de administración de licencias."""

ADMIN_MAIN = """
  <main class="container-fluid py-4 px-3 px-lg-4">
    <motion id="adminApp">
      <motion id="adminLoginPanel" class="row justify-content-center">
        <motion class="col-12 col-md-6 col-lg-5 col-xl-4">
          <motion class="card shadow-sm border-0">
            <motion class="card-header py-3">
              <h1 class="h5 mb-0"><i class="bi bi-shield-lock me-2"></i>Administración</h1>
            </motion>
            <motion class="card-body">
              <p class="small text-muted">Licencias Solomon y cupo de cámaras Vision Ganon.</p>
              <form id="adminLoginForm" autocomplete="off">
                <label for="adminPassword" class="form-label">Contraseña</label>
                <input type="password" class="form-control mb-3" id="adminPassword" required autocomplete="current-password" />
                <button type="submit" class="btn btn-primary w-100">Entrar</button>
              </form>
              <p id="adminLoginMsg" class="small text-danger mt-2 mb-0" aria-live="polite"></p>
            </motion>
          </motion>
        </motion>
      </motion>
      <motion id="adminDashboardPanel" class="d-none">
        <motion class="d-flex flex-wrap align-items-center justify-content-between gap-2 mb-3">
          <h1 class="h4 mb-0">Licencias y conexiones</h1>
          <motion class="d-flex gap-2">
            <button type="button" class="btn btn-sm btn-outline-primary" id="adminRefreshBtn">Actualizar</button>
            <button type="button" class="btn btn-sm btn-outline-secondary" id="adminLogoutBtn">Salir</button>
          </motion>
        </motion>
        <motion class="row g-3 mb-3">
          <motion class="col-12 col-md-5">
            <motion class="card border-0 shadow-sm h-100 border-primary border-opacity-25">
              <motion class="card-body py-3 text-center">
                <motion class="text-muted small">Cámaras IPCAM (esta app)</motion>
                <motion class="fs-2 fw-bold text-primary" id="admUsage">—</motion>
                <motion class="small text-muted" id="admUsageSub">—</motion>
              </motion>
            </motion>
          </motion>
          <motion class="col-12 col-md-4">
            <motion class="card border-0 shadow-sm h-100">
              <motion class="card-body py-3 d-flex flex-column justify-content-center">
                <motion class="text-muted small mb-1">Origen del cupo</motion>
                <motion class="fw-semibold mb-1" id="admLicenseTitle">—</motion>
                <motion class="small text-muted mb-0" id="admLicenseDetail">—</motion>
              </motion>
            </motion>
          </motion>
          <motion class="col-12 col-md-3">
            <motion class="card border-0 shadow-sm h-100">
              <motion class="card-body py-3 text-center">
                <motion class="text-muted small">Sesiones en Solomon</motion>
                <motion class="fs-3 fw-bold" id="admSolomonDev">—</motion>
                <motion class="small text-muted">dispositivos (<code>/device</code>)</motion>
              </motion>
            </motion>
          </motion>
        </motion>
        <motion class="row g-3">
          <motion class="col-12 col-lg-5">
            <motion class="card shadow-sm border-0 h-100">
              <motion class="card-header py-2 small fw-semibold">Elevar cupo (Vision Ganon)</motion>
              <motion class="card-body">
                <p class="small text-muted">Solo puedes <strong>elevar</strong> el cupo respecto a <code>max_connections</code> de Solomon (no poner un número menor). Vacío = sin tope admin (solo licencia nativa).</p>
                <form id="adminOverrideForm">
                  <label for="adminMaxConn" class="form-label">Máx. cámaras simultáneas (elevación)</label>
                  <input type="number" class="form-control mb-2" id="adminMaxConn" min="1" max="999" placeholder="Ej. 10 (vacío = solo Solomon)" />
                  <p class="small text-muted mb-2" id="adminMaxConnHint"></p>
                  <label for="adminNotes" class="form-label">Notas</label>
                  <textarea class="form-control mb-3" id="adminNotes" rows="2" maxlength="2000"></textarea>
                  <motion class="d-flex flex-wrap gap-2">
                    <button type="submit" class="btn btn-primary btn-sm">Guardar tope</button>
                    <button type="button" class="btn btn-outline-danger btn-sm" id="adminClearOverrideBtn">Quitar tope admin</button>
                  </motion>
                </form>
                <p id="adminOverrideMsg" class="small mt-2 mb-0" aria-live="polite"></p>
              </motion>
            </motion>
          </motion>
          <motion class="col-12 col-lg-7">
            <motion class="card shadow-sm border-0 mb-3">
              <motion class="card-header py-2 small fw-semibold">Licencia Solomon (<code>/sol_server/version</code>)</motion>
              <motion class="card-body p-2">
                <pre id="admSolomonVersion" class="small mb-0 bg-light border rounded p-2 text-break" style="max-height:14rem;overflow:auto;white-space:pre-wrap;"></pre>
              </motion>
            </motion>
            <motion class="card shadow-sm border-0">
              <motion class="card-header py-2 small fw-semibold">Dispositivos Solomon (<code>/sol_server/device</code>)</motion>
              <motion class="card-body p-2">
                <motion id="admDevicesTable" class="table-responsive small"></motion>
              </motion>
            </motion>
          </motion>
        </motion>
      </motion>
    </motion>
  </main>
"""

ADMIN_MAIN = ADMIN_MAIN.replace("<motion", "<div").replace("</motion>", "</div>")

ADMIN_JS = """
  <script>
    (function () {
      var loginPanel = document.getElementById('adminLoginPanel');
      var dashPanel = document.getElementById('adminDashboardPanel');
      var loginForm = document.getElementById('adminLoginForm');
      var loginMsg = document.getElementById('adminLoginMsg');
      var overrideForm = document.getElementById('adminOverrideForm');
      var overrideMsg = document.getElementById('adminOverrideMsg');
      function showLogin() {
        if (loginPanel) loginPanel.classList.remove('d-none');
        if (dashPanel) dashPanel.classList.add('d-none');
      }
      function showDash() {
        if (loginPanel) loginPanel.classList.add('d-none');
        if (dashPanel) dashPanel.classList.remove('d-none');
      }
      function esc(s) {
        return String(s == null ? '' : s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
      }
      function renderDevices(devices) {
        var el = document.getElementById('admDevicesTable');
        if (!el) return;
        if (!devices || !devices.length) {
          el.innerHTML = '<p class="text-muted mb-0">Sin dispositivos.</p>';
          return;
        }
        var h = '<table class="table table-sm table-striped mb-0"><thead><tr>';
        ['device_id','device_name','user_name','client','last_login_time'].forEach(function (c) {
          h += '<th>' + esc(c) + '</th>';
        });
        h += '</tr></thead><tbody>';
        devices.forEach(function (d) {
          h += '<tr>';
          ['device_id','device_name','user_name','client','last_login_time'].forEach(function (k) {
            h += '<td>' + esc(d[k]) + '</td>';
          });
          h += '</tr>';
        });
        h += '</tbody></table>';
        el.innerHTML = h;
      }
      function fillDashboard(st) {
        var run = st.running_cameras != null ? Number(st.running_cameras) : null;
        var max = st.effective_max_connections != null ? Number(st.effective_max_connections) : null;
        var free = st.slots_available != null ? Number(st.slots_available) : null;
        var usageEl = document.getElementById('admUsage');
        var usageSub = document.getElementById('admUsageSub');
        if (usageEl) {
          usageEl.textContent = (run != null && max != null) ? (run + ' / ' + max) : '—';
        }
        if (usageSub) {
          if (run != null && max != null && free != null) {
            usageSub.textContent = run + ' en marcha · ' + free + ' plaza' + (free === 1 ? '' : 's') + ' libre' + (free === 1 ? '' : 's');
          } else {
            usageSub.textContent = 'en marcha · cupo';
          }
        }
        var licTitle = document.getElementById('admLicenseTitle');
        var licDetail = document.getElementById('admLicenseDetail');
        var solMax = st.solomon_max_connections;
        var adminOv = st.admin_max_connections_override;
        var minOv = st.min_admin_override != null ? Number(st.min_admin_override) : null;
        var hintEl = document.getElementById('adminMaxConnHint');
        var maxInp = document.getElementById('adminMaxConn');
        if (minOv != null && minOv > 0) {
          window._ipcamAdminMinOverride = minOv;
          if (maxInp) maxInp.min = String(minOv);
          if (hintEl) hintEl.textContent = 'Mínimo permitido: ' + minOv + ' (licencia Solomon). Usa ' + minOv + ' o más, o deja vacío.';
        } else {
          window._ipcamAdminMinOverride = null;
          if (hintEl) hintEl.textContent = '';
        }
        if (st.admin_override_ignored && hintEl) {
          hintEl.className = 'small text-warning mb-2';
          hintEl.textContent = 'Hay un tope guardado por debajo de Solomon; no aplica. Sube el valor o quita el tope admin.';
        } else if (hintEl) {
          hintEl.className = 'small text-muted mb-2';
        }
        if (licTitle && licDetail) {
          if (st.license_source === 'admin_override' && adminOv != null) {
            licTitle.textContent = 'Tope Vision Ganon (admin)';
            licDetail.textContent = 'Máximo ' + adminOv + ' cámaras en esta app'
              + (solMax != null ? ' · licencia Solomon: ' + solMax : '');
          } else if (solMax != null) {
            licTitle.textContent = 'Licencia Solomon';
            licDetail.textContent = 'max_connections = ' + solMax + ' (sin tope admin elevado)';
          } else if (st.solomon_error) {
            licTitle.textContent = 'Licencia Solomon';
            licDetail.textContent = 'No disponible: ' + st.solomon_error;
          } else {
            licTitle.textContent = '—';
            licDetail.textContent = 'Sin datos de Solomon';
          }
        }
        var sol = st.solomon || {};
        document.getElementById('admSolomonDev').textContent = sol.solomon_device_total != null ? String(sol.solomon_device_total) : '—';
        var pre = document.getElementById('admSolomonVersion');
        if (pre) {
          if (st.solomon_error) pre.textContent = 'Error: ' + st.solomon_error;
          else if (sol) pre.textContent = JSON.stringify(sol, null, 2);
          else pre.textContent = '(sin datos)';
        }
        renderDevices(sol.devices || []);
        var ov = document.getElementById('adminMaxConn');
        var notes = document.getElementById('adminNotes');
        if (ov) ov.value = st.admin_max_connections_override != null ? String(st.admin_max_connections_override) : '';
        if (notes) notes.value = st.admin_notes || '';
      }
      async function loadLicense() {
        var res = await fetch('/api/admin/license', { credentials: 'same-origin' });
        if (res.status === 401) { showLogin(); return; }
        var st = await res.json();
        fillDashboard(st);
      }
      async function checkSession() {
        try {
          var res = await fetch('/api/admin/me', { credentials: 'same-origin' });
          if (res.ok) { showDash(); await loadLicense(); return; }
        } catch (e) {}
        showLogin();
      }
      if (loginForm) {
        loginForm.addEventListener('submit', async function (e) {
          e.preventDefault();
          if (loginMsg) loginMsg.textContent = '';
          var pw = document.getElementById('adminPassword').value;
          var res = await fetch('/api/admin/login', {
            method: 'POST',
            credentials: 'same-origin',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ password: pw })
          });
          if (!res.ok) {
            if (loginMsg) loginMsg.textContent = 'Contraseña incorrecta.';
            return;
          }
          showDash();
          await loadLicense();
        });
      }
      var logoutBtn = document.getElementById('adminLogoutBtn');
      if (logoutBtn) {
        logoutBtn.addEventListener('click', async function () {
          await fetch('/api/admin/logout', { method: 'POST', credentials: 'same-origin' });
          showLogin();
        });
      }
      var refreshBtn = document.getElementById('adminRefreshBtn');
      if (refreshBtn) refreshBtn.addEventListener('click', function () { loadLicense(); });
      if (overrideForm) {
        overrideForm.addEventListener('submit', async function (e) {
          e.preventDefault();
          if (overrideMsg) { overrideMsg.textContent = ''; overrideMsg.className = 'small mt-2 mb-0'; }
          var raw = document.getElementById('adminMaxConn').value.trim();
          var minAllowed = window._ipcamAdminMinOverride;
          if (raw !== '' && minAllowed != null) {
            var nTry = parseInt(raw, 10);
            if (!Number.isFinite(nTry) || nTry < minAllowed) {
              if (overrideMsg) {
                overrideMsg.className = 'small text-danger mt-2 mb-0';
                overrideMsg.textContent = 'El tope debe ser al menos ' + minAllowed + ' (licencia Solomon). Solo puedes elevar el cupo.';
              }
              return;
            }
          }
          var body = {
            max_connections: raw === '' ? null : parseInt(raw, 10),
            notes: document.getElementById('adminNotes').value || ''
          };
          var res = await fetch('/api/admin/license/override', {
            method: 'PUT',
            credentials: 'same-origin',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(body)
          });
          var data = await res.json().catch(function () { return {}; });
          if (!res.ok) {
            if (overrideMsg) {
              overrideMsg.className = 'small text-danger mt-2 mb-0';
              var det = data && data.detail;
              if (Array.isArray(det)) det = det.map(function (x) { return x.msg || String(x); }).join('; ');
              overrideMsg.textContent = det ? String(det) : 'Error al guardar';
            }
            return;
          }
          if (overrideMsg) {
            overrideMsg.className = 'small text-success mt-2 mb-0';
            overrideMsg.textContent = 'Guardado.';
          }
          if (data.status) fillDashboard(data.status);
        });
      }
      var clearBtn = document.getElementById('adminClearOverrideBtn');
      if (clearBtn) {
        clearBtn.addEventListener('click', async function () {
          document.getElementById('adminMaxConn').value = '';
          var res = await fetch('/api/admin/license/override', {
            method: 'PUT',
            credentials: 'same-origin',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ max_connections: null, notes: document.getElementById('adminNotes').value || '' })
          });
          var data = await res.json().catch(function () { return {}; });
          if (data.status) fillDashboard(data.status);
          if (overrideMsg) {
            overrideMsg.className = 'small text-success mt-2 mb-0';
            overrideMsg.textContent = 'Tope admin eliminado; se usa licencia Solomon.';
          }
        });
      }
      checkSession();
      setInterval(function () {
        if (dashPanel && !dashPanel.classList.contains('d-none')) loadLicense();
      }, 8000);
    })();
  </script>
"""

