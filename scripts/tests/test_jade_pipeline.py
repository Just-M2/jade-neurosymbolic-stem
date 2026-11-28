"""Suite de pruebas de regresión integral del ecosistema JADE."""

from __future__ import annotations

import datetime as dt
import importlib.util
import sys
import unittest
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = SCRIPTS_DIR.parents[1]
ESQUEMA_SCRIPTS = WORKSPACE_ROOT / ".agent" / "skills" / "esquema-interactivo" / "scripts"
MANIM_SCRIPTS = WORKSPACE_ROOT / ".agent" / "skills" / "generar-esquema" / "scripts"
INGESTA_SCRIPTS = WORKSPACE_ROOT / ".agent" / "skills" / "ingestar-libro" / "scripts"

for p in (SCRIPTS_DIR, ESQUEMA_SCRIPTS, MANIM_SCRIPTS, INGESTA_SCRIPTS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import banco_ejercicios
import empaquetar_html
import extraer_indice
import hook_presencia
import indexar_boveda
import ingestar_pagina
import jade_presencia
import jade_state
import leer_pdf
import motor_fisico
import run_julia
import verificar_formulas
import verificar_respuesta
import yaml_utils

COMPANION_DIR = WORKSPACE_ROOT / "apps" / "jade_companion"
if str(COMPANION_DIR) not in sys.path:
    sys.path.insert(0, str(COMPANION_DIR))
import agent_runtime
import companion_app
import event_bus
import hotkey_manager
import voice_service
import wake_listener
import workspace_services


class TestEstadoSM2(unittest.TestCase):
    def test_sm2_progression_and_reset(self) -> None:
        item = {"nivel_dominio": 0, "easiness": 2.5, "repeticiones": 0, "intervalo_dias": 0}
        d0 = dt.date(2026, 11, 18)
        jade_state.aplicar_sm2(item, calidad=5, fecha=d0)
        self.assertEqual(item["intervalo_dias"], 1)
        self.assertGreaterEqual(item["nivel_dominio"], 3)

        jade_state.aplicar_sm2(item, calidad=5, fecha=d0 + dt.timedelta(days=1))
        self.assertEqual(item["intervalo_dias"], 6)

        jade_state.aplicar_sm2(item, calidad=1, fecha=d0 + dt.timedelta(days=7))
        self.assertEqual(item["repeticiones"], 0)
        self.assertEqual(item["intervalo_dias"], 1)

    def test_gatekeeper_prerrequisitos(self) -> None:
        estado = {
            "temas": {
                "Base": {"nivel_dominio": 2, "prerrequisitos": []},
                "Avanzado": {"nivel_dominio": 0, "prerrequisitos": ["Base"]},
            }
        }
        chk = jade_state.verificar_prerrequisitos(estado, "Avanzado", umbral=3)
        self.assertFalse(chk["listo"])
        self.assertEqual(chk["prerrequisitos_pendientes"][0]["slug"], "Base")

        estado["temas"]["Base"]["nivel_dominio"] = 4
        chk2 = jade_state.verificar_prerrequisitos(estado, "Avanzado", umbral=3)
        self.assertTrue(chk2["listo"])


class TestBancoYVerificador(unittest.TestCase):
    def test_cauchy_and_error_diagnostics(self) -> None:
        ej = banco_ejercicios.generar_ejercicio("tensor_cauchy", seed=42)
        sol = ej["solucion"]
        ok = verificar_respuesta.verificar(ej, {"su": sol["su"], "sn": sol["sn"], "st_mag": sol["st_mag"], "unidad": "MPa"})
        self.assertTrue(ok["correcto"])
        self.assertEqual(ok["codigo_error"], "CORRECTO")

        # Trampa de no normalizar v
        import numpy as np

        S = np.array(ej["datos"]["S"])
        v = np.array(ej["datos"]["v_no_unitario"])
        err_norm = verificar_respuesta.verificar(ej, {"su": (S @ v).tolist(), "sn": sol["sn"], "st_mag": sol["st_mag"]})
        self.assertEqual(err_norm["codigo_error"], "ERROR_NORMALIZACION_U")

        # Trampa de signo invertido
        err_sig = verificar_respuesta.verificar(ej, {"su": [-x for x in sol["su"]], "sn": -sol["sn"], "st_mag": sol["st_mag"]})
        self.assertEqual(err_sig["codigo_error"], "ERROR_SIGNO")

        # Trampa de unidades incorrectas
        err_unit = verificar_respuesta.verificar(ej, {"su": sol["su"], "sn": sol["sn"], "st_mag": sol["st_mag"], "unidad": "Pa"})
        self.assertEqual(err_unit["codigo_error"], "ERROR_UNIDADES")

        # Trampa de matriz transpuesta (Castillo p. 10)
        ej_asym = {
            "tipo": "tensor_cauchy",
            "datos": {
                "S": [[10.0, 20.0, 0.0], [0.0, 30.0, 0.0], [0.0, 0.0, 40.0]],
                "v_no_unitario": [3.0, 4.0, 0.0],
                "u": [0.6, 0.8, 0.0],
            },
            "solucion": {"su": [22.0, 24.0, 0.0], "sn": 32.4, "st_mag": 3.2},
        }
        err_trans = verificar_respuesta.verificar(ej_asym, {"su": [6.0, 36.0, 0.0], "sn": 32.4, "st_mag": 3.2})
        self.assertEqual(err_trans["codigo_error"], "ERROR_CONVENCION_TRANSPUESTA")

    def test_esfuerzos_principales(self) -> None:
        ej = banco_ejercicios.generar_ejercicio("esfuerzos_principales", seed=7)
        p = ej["solucion"]["principales"]
        self.assertTrue(verificar_respuesta.verificar(ej, {"principales": p})["correcto"])
        self.assertEqual(verificar_respuesta.verificar(ej, {"principales": [-x for x in p]})["codigo_error"], "ERROR_SIGNO")

    def test_desigualdad_zill_y_diagnostico(self) -> None:
        ej = {
            "tipo": "desigualdades_zill",
            "solucion": {"sympy_srepr": "Interval(-2, 3, False, False)"},
        }
        self.assertTrue(verificar_respuesta.verificar(ej, {"intervalo": "[-2, 3]"})["correcto"])
        self.assertEqual(verificar_respuesta.verificar(ej, {"intervalo": "(-2, 3)"})["codigo_error"], "ERROR_EXTREMOS_ABIERTOS_CERRADOS")
        self.assertEqual(verificar_respuesta.verificar(ej, {"intervalo": "(-oo, -2) U (3, oo)"})["codigo_error"], "ERROR_SIGNO")

        ej_d = banco_ejercicios.generar_ejercicio("diagnostico_precalculo", seed=3)
        self.assertTrue(verificar_respuesta.verificar(ej_d, {"valor": ej_d["solucion"]["valor_exacto"]})["correcto"])


class TestMotorFisico(unittest.TestCase):
    def test_equilibrio_tetraedro_y_limite(self) -> None:
        est = motor_fisico.estado_tetraedro_cauchy(2.15, 1.10, 1.30)
        self.assertLess(est.equilibrio_residual, 1e-11)

        lim_ini = motor_fisico.estado_esfuerzo_limite(0.0)
        lim_fin = motor_fisico.estado_esfuerzo_limite(1.0)
        self.assertAlmostEqual(lim_ini["s_aprox_mpa"], 28.5, places=6)
        self.assertLess(abs(lim_fin["s_aprox_mpa"] - 25.0), 0.05)

        bar = motor_fisico.estado_subtangente_barrow(1.8)
        self.assertAlmostEqual(bar["y1"] / bar["st"], bar["m"], places=12)


class TestBovedaYHTML(unittest.TestCase):
    def test_rag_y_auditoria_boveda(self) -> None:
        rep = indexar_boveda.auditar_boveda()
        self.assertTrue(rep["ok"], f"Auditoría de bóveda reportó fallos: {rep}")
        hits = indexar_boveda.buscar_en_indice("tetraedro 4.7")
        self.assertTrue(any("Tensor" in h["slug"] or "Cauchy" in h["slug"] or "Estado" in h["slug"] for h in hits))

    def test_html_validators_and_builds(self) -> None:
        self.assertTrue(empaquetar_html.validar_contrato_tema("const DEFAULTS={};", "mal.js"))
        errs = empaquetar_html.validar_esquema_html('<script>const s = "x₁";</script>', "bad.html")
        self.assertTrue(any("U+2081" in e for e in errs))
        errs_r = empaquetar_html.validar_esquema_html('<script>const s = r"\\vec{u}";</script>', "bad.html")
        self.assertTrue(any('r"..."' in e for e in errs_r))

        for name in ("subtangente_barrow_tfc.html", "esfuerzo_limite.html", "tetraedro_cauchy.html"):
            ruta = WORKSPACE_ROOT / "esquemas_html" / name
            self.assertTrue(ruta.exists(), f"Falta {ruta}")
            txt = ruta.read_text(encoding="utf-8")
            self.assertIn("TOPIC_JS_START", txt)
            self.assertEqual(empaquetar_html.validar_esquema_html(txt, name), [])

    def test_extraer_indice_pdf(self) -> None:
        pdf = WORKSPACE_ROOT / "libros" / "Matemáticas 1, Cálculo Diferencial - Dennis G. Zill, Warren S. Wright.pdf"
        info = extraer_indice.extraer_indice(str(pdf))
        self.assertEqual(info["paginas"], 417)
        self.assertTrue(len(info["toc"]) > 0 or info["offset_pdf_estimado"] is not None)

    def test_julia_runner(self) -> None:
        jl = WORKSPACE_ROOT / "_tmp" / "verificar_p23_zill.jl"
        if not jl.exists():
            jl.parent.mkdir(parents=True, exist_ok=True)
            jl.write_text(
                'exacto = sqrt(1 + 0.2)\n'
                'println("Exacto sqrt(1.2) = ", round(exacto; digits=8))\n'
                '@assert isapprox(exacto, 1.09544512; atol=1e-6)\n',
                encoding="utf-8",
            )
        res = run_julia.ejecutar_julia(jl)
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("Exacto sqrt(1.2)", res.stdout)

    def test_presencia_y_companion_smoke(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as td:
            tmp_json = Path(td) / "jade_presencia.json"
            pres = jade_presencia.actualizar_presencia(
                estado="pizarron",
                mensaje="Prueba unitaria de presencia",
                origen="test_jade_pipeline.py",
                formula_latex=r"\vec{s}_u = \mathbf{S}\,\hat{u}",
                vista_sugerida="formula",
                ruta=tmp_json,
            )
            self.assertEqual(pres["estado"], "pizarron")
            self.assertTrue(tmp_json.exists())
            leido = jade_presencia.cargar_presencia(ruta=tmp_json)
            self.assertEqual(leido["formula_latex"], r"\vec{s}_u = \mathbf{S}\,\hat{u}")

        self.assertEqual(companion_app.run_smoke_test(), 0)

    def test_hook_presencia_transiciones(self) -> None:
        import json
        import tempfile
        from unittest import mock

        with tempfile.TemporaryDirectory() as td:
            tmp_dir = Path(td)
            tmp_json = tmp_dir / "jade_presencia.json"
            tmp_inbox = tmp_dir / "jade_inbox.json"
            transcript = tmp_dir / "transcript.jsonl"
            transcript.write_text(
                json.dumps(
                    {
                        "type": "PLANNER_RESPONSE",
                        "content": "El vector esfuerzo proyectado cumple:\n$$\\vec{s}_u = \\mathbf{S}\\,\\hat{u}$$\n¿Qué dirección toma?",
                    }
                )
                + "\n",
                encoding="utf-8",
            )

            # 0. Por defecto (en pausa temporal), el hook y actualizar_presencia_segura son no-op
            with mock.patch.object(hook_presencia, "_asegurar_ventana_activa") as mock_launch:
                out_paused_pre = hook_presencia.procesar_evento(
                    {"hookEventName": "PreInvocation"},
                    ruta_presencia=tmp_json,
                    inbox_ruta=tmp_inbox,
                )
                out_paused_stop = hook_presencia.procesar_evento(
                    {"hookEventName": "Stop", "transcriptPath": str(transcript)},
                    ruta_presencia=tmp_json,
                    inbox_ruta=tmp_inbox,
                )
                jade_presencia.actualizar_presencia_segura(
                    estado="pizarron",
                    mensaje="No debe escribir mientras esté en pausa",
                    origen="test_pausa",
                    ruta=tmp_json,
                )
                self.assertEqual(out_paused_pre, {})
                self.assertEqual(out_paused_stop, {"decision": "allow"})
                mock_launch.assert_not_called()
                self.assertFalse(tmp_json.exists())

            # Probar hitbox de chat local + SymPy + consumo de inbox en PreInvocation (cuando se reactive)
            res_chat = jade_presencia.procesar_mensaje_chat(
                "deriva x^3 + 2x", ruta=tmp_json, inbox_ruta=tmp_inbox
            )
            self.assertTrue(res_chat["ok"])
            self.assertEqual(res_chat["presencia"]["vista_sugerida"], "formula")
            self.assertIn("3 x^{2} + 2", res_chat["presencia"]["formula_latex"])

            with mock.patch.dict("os.environ", {"JADE_COMPANION_ENABLED": "1"}), mock.patch.object(
                hook_presencia, "_asegurar_ventana_activa"
            ):
                out_pre = hook_presencia.procesar_evento(
                    {"hookEventName": "PreInvocation"},
                    ruta_presencia=tmp_json,
                    inbox_ruta=tmp_inbox,
                )
                self.assertIn("injectSteps", out_pre)
                self.assertIn("deriva x^3 + 2x", out_pre["injectSteps"][0]["systemMessage"]["systemMessage"])
                self.assertEqual(jade_presencia.cargar_presencia(ruta=tmp_json)["estado"], "calculando")

                out_stop = hook_presencia.procesar_evento(
                    {"hookEventName": "Stop", "transcriptPath": str(transcript)},
                    ruta_presencia=tmp_json,
                    inbox_ruta=tmp_inbox,
                )
                self.assertEqual(out_stop, {"decision": "allow"})
                estado_post = jade_presencia.cargar_presencia(ruta=tmp_json)
                self.assertEqual(estado_post["vista_sugerida"], "formula")
                self.assertEqual(estado_post["formula_latex"], r"\vec{s}_u = \mathbf{S}\,\hat{u}")

                # Si un script ya actualizó el estado recientemente, Stop no lo sobrescribe
                jade_presencia.actualizar_presencia(
                    estado="celebrando",
                    mensaje="Desde script",
                    origen="verificar_respuesta.py",
                    vista_sugerida="avatar",
                    ruta=tmp_json,
                )
                hook_presencia.procesar_evento(
                    {"hookEventName": "Stop", "transcriptPath": str(transcript)},
                    ruta_presencia=tmp_json,
                    inbox_ruta=tmp_inbox,
                )
                estado_resp = jade_presencia.cargar_presencia(ruta=tmp_json)
                self.assertEqual(estado_resp["estado"], "celebrando")
                self.assertEqual(estado_resp["vista_sugerida"], "avatar")

                # Cuando Companion gestiona agy directamente, el hook no sobrescribe el estado
                with mock.patch.dict("os.environ", {"JADE_COMPANION_MANAGED": "1"}):
                    out_managed_pre = hook_presencia.procesar_evento(
                        {"hookEventName": "PreInvocation"},
                        ruta_presencia=tmp_json,
                        inbox_ruta=tmp_inbox,
                    )
                    out_managed_stop = hook_presencia.procesar_evento(
                        {"hookEventName": "Stop", "transcriptPath": str(transcript)},
                        ruta_presencia=tmp_json,
                        inbox_ruta=tmp_inbox,
                    )
                    self.assertEqual(out_managed_pre, {})
                    self.assertEqual(out_managed_stop, {"decision": "allow"})

    def test_companion_v2_services_and_bus(self) -> None:
        # 1. EventBus SSE pub/sub
        bus = event_bus.EventBus()
        sub_id, q = bus.subscribe()
        bus.publish("token_delta", {"turn_id": "t1", "delta": "hola"})
        ev_name, payload = q.get(timeout=1.0)
        self.assertEqual(ev_name, "token_delta")
        self.assertEqual(payload["delta"], "hola")
        bus.unsubscribe(sub_id)

        # 2. Extractor de artefactos de escenario (Julia + LaTeX + wikilink)
        md = (
            "Veamos [[Formula-Tensor-Esfuerzo-Cauchy]] y su cálculo en Julia:\n"
            "$$\\vec{s}_u = \\mathbf{S}\\,\\hat{u}$$\n"
            "```julia\nusing LinearAlgebra\nprintln(eigvals([10 0; 0 20]))\n```\n"
        )
        arts = workspace_services.extract_stage_artifacts(md)
        self.assertEqual(arts["suggested_stage"]["vista"], "codigo")
        self.assertEqual(arts["suggested_stage"]["codigo_lenguaje"], "julia")
        self.assertTrue(arts["formulas"])
        self.assertIn("Formula-Tensor-Esfuerzo-Cauchy", arts["notes"])

        spoken = workspace_services.build_spoken_summary(md)
        self.assertNotIn("```", spoken)
        self.assertNotIn("$$", spoken)

        # 3. Lector de notas Obsidian con frontmatter y wikilinks
        note = workspace_services.read_vault_note("Formula-Tensor-Esfuerzo-Cauchy")
        self.assertIsNotNone(note)
        assert note is not None
        self.assertEqual(note["tipo"], "formula")
        self.assertTrue(len(note["prerrequisitos"]) >= 1)

        # 4. Descubrimiento de agy.exe
        self.assertIsNotNone(agent_runtime.find_agy_executable())

    def test_companion_reposo_y_atajo_global(self) -> None:
        import tempfile

        # 1. Normalización y validación de atajos
        mods, vk, canon = hotkey_manager.parse_hotkey("alt + ctrl + j")
        self.assertEqual(canon, "Ctrl+Alt+J")
        self.assertEqual(vk, ord("J"))
        self.assertTrue(mods & hotkey_manager.MOD_NOREPEAT)
        self.assertEqual(hotkey_manager.normalize_hotkey("f9"), "F9")
        self.assertEqual(hotkey_manager.normalize_hotkey("shift+ctrl+espacio"), "Ctrl+Shift+Space")
        with self.assertRaises(ValueError):
            hotkey_manager.parse_hotkey("A")
        with self.assertRaises(ValueError):
            hotkey_manager.parse_hotkey("Ctrl+Alt+")

        # 2. Registro real Win32, reasignación en caliente y rollback ante conflicto
        if sys.platform == "win32":
            mgr1 = hotkey_manager.GlobalHotkeyManager(lambda: None, hotkey="Ctrl+Alt+F11", enabled=True)
            mgr2 = hotkey_manager.GlobalHotkeyManager(lambda: None, hotkey="Ctrl+Alt+F12", enabled=True)
            try:
                st1 = mgr1.start(allow_fallback=False)
                st2 = mgr2.start(allow_fallback=False)
                self.assertTrue(st1["hotkey_registered"])
                self.assertTrue(st2["hotkey_registered"])

                # Intentar robar el atajo de mgr2 debe fallar y conservar Ctrl+Alt+F11
                conflict = mgr1.set_hotkey("Ctrl+Alt+F12")
                self.assertFalse(conflict["ok"])
                self.assertEqual(conflict["hotkey"], "Ctrl+Alt+F11")
                self.assertTrue(conflict["hotkey_registered"])

                # Reasignación limpia a una tecla libre
                ok_rebind = mgr1.set_hotkey("Ctrl+Shift+F11")
                self.assertTrue(ok_rebind["ok"])
                self.assertEqual(ok_rebind["hotkey"], "Ctrl+Shift+F11")
                self.assertTrue(ok_rebind["hotkey_registered"])
            finally:
                mgr1.stop()
                mgr2.stop()

        # 3. Ciclo de estado Modo Reposo + memoria del modo previo + persistencia de atajo
        with tempfile.TemporaryDirectory() as td:
            prefs = Path(td) / "companion_prefs.json"
            bus = event_bus.EventBus()
            mon = event_bus.TelemetryMonitor(bus)
            rt = companion_app._SmokeMockRuntime(bus)
            state = companion_app.CompanionState(
                bus=bus,
                telemetry=mon,
                runtime=rt,
                prefs_path=prefs,
                enable_global_hotkey=False,
            )
            sub_id, q = bus.subscribe()
            try:
                state.set_layout_mode("split", from_user=True)
                self.assertEqual(state.layout_mode, "split")

                snap_sleep = state.enter_sleep(from_user=True)
                self.assertEqual(snap_sleep["layout_mode"], "reposo")
                self.assertTrue(snap_sleep["sleeping"])
                self.assertEqual(snap_sleep["last_active_mode"], "split")

                # Un cambio pasivo no debe despertar a JADE del reposo
                self.assertEqual(state.set_layout_mode("chat", from_user=False), "reposo")

                # Alternar despierta al último modo activo ('split') con foco en input
                snap_wake = state.toggle_sleep(from_hotkey=True)
                self.assertEqual(snap_wake["layout_mode"], "split")
                self.assertFalse(snap_wake["sleeping"])

                # Verificar evento SSE con focus_input=True
                events = []
                while not q.empty():
                    events.append(q.get_nowait())
                self.assertTrue(any(ev == "window_update" and data.get("focus_input") is True for ev, data in events))

                # Persistencia de atajo personalizado
                hk_res = state.set_hotkey("Alt+Shift+J")
                self.assertTrue(hk_res["ok"])
                self.assertEqual(hotkey_manager.load_saved_hotkey(prefs), "Alt+Shift+J")
            finally:
                bus.unsubscribe(sub_id)
                state.stop_hotkey()

    def test_companion_voz_y_limpieza_hablada(self) -> None:
        import tempfile

        # 1. Limpieza de LaTeX, código y wikilinks para lectura natural en español
        md = (
            "Veamos [[Formula-Tensor-Esfuerzo-Cauchy|el tensor de Cauchy]]:\n"
            "El esfuerzo normal $\\sigma_n = \\vec{s}_u \\cdot \\hat{u}$ cumple $\\Delta A \\to 0$.\n"
            "$$\\vec{s}_u = \\mathbf{S}\\,\\hat{u}$$\n"
            "```julia\nprintln(2 + 2)\n```\n"
            "¿Qué pasa si giras el plano 45°?"
        )
        spoken = voice_service.prepare_spoken_text(md)
        self.assertIn("el tensor de Cauchy", spoken)
        self.assertIn("sigma sub n", spoken)
        self.assertIn("tiende a", spoken)
        self.assertNotIn("```", spoken)
        self.assertNotIn("$$", spoken)
        self.assertNotIn("println", spoken)

        chunks = voice_service.split_speech_chunks(spoken, first_chunk_max=90, chunk_max=140)
        self.assertGreaterEqual(len(chunks), 2)
        self.assertLessEqual(len(chunks[0]), 95)

        # Solo código -> respuesta hablada contextual en lugar de silencio
        only_code = voice_service.prepare_spoken_text("```julia\nx = 1\n```")
        self.assertIn("código", only_code.lower())

        # 2. Preferencias persistentes, eventos SSE speak/stop y fallback local
        with tempfile.TemporaryDirectory() as td:
            prefs = Path(td) / "companion_prefs.json"
            bus = event_bus.EventBus()
            mon = event_bus.TelemetryMonitor(bus)
            rt = companion_app._SmokeMockRuntime(bus)
            state = companion_app.CompanionState(
                bus=bus,
                telemetry=mon,
                runtime=rt,
                prefs_path=prefs,
                enable_global_hotkey=False,
            )
            sub_id, q = bus.subscribe()
            try:
                snap = state.update_voice(enabled=True, voice_id="es-CO-SalomeNeural", rate="+16%")
                self.assertTrue(snap["voice_enabled"])
                self.assertEqual(snap["voice_id"], "es-CO-SalomeNeural")
                self.assertEqual(snap["voice_rate"], "+16%")

                # Verificar persistencia al recargar VoiceService
                vs2 = voice_service.VoiceService(prefs_path=prefs)
                self.assertEqual(vs2.status()["voice_id"], "es-CO-SalomeNeural")
                self.assertEqual(vs2.status()["voice_rate"], "+16%")

                # En modo local:es-MX synthesize_mp3 debe indicar fallback local (sin llamar a red)
                state.update_voice(voice_id="local:es-MX")
                with self.assertRaises(RuntimeError):
                    state.voice.synthesize_mp3("Prueba local")

                # Acción speak publica evento SSE voice_speak con chunks listos
                res_sp = state.speak_text("Hola Yeltsin. Probando voz de JADE.", force=True)
                self.assertTrue(res_sp["ok"])
                state.stop_speaking()
                evs = []
                while not q.empty():
                    evs.append(q.get_nowait())
                self.assertTrue(any(ev == "voice_speak" and d.get("chunks") for ev, d in evs))
                self.assertTrue(any(ev == "voice_stop" for ev, _ in evs))
            finally:
                bus.unsubscribe(sub_id)
                state.voice.shutdown()
                state.stop_hotkey()

    def test_companion_activacion_voz_presencia_y_autoreposo(self) -> None:
        import tempfile

        # 1. Detección de comando de activación por voz y meta-comandos
        self.assertTrue(wake_listener.matches_wake_phrase("jade"))
        self.assertTrue(wake_listener.matches_wake_phrase("Oye Jade, explícame el esfuerzo normal"))
        self.assertFalse(wake_listener.matches_wake_phrase("hola mundo"))
        self.assertEqual(
            wake_listener.strip_wake_phrase("Oye Jade, explícame el esfuerzo normal"),
            "explícame el esfuerzo normal",
        )
        self.assertEqual(wake_listener.classify_voice_meta_command("entra en reposo"), "sleep")
        self.assertEqual(wake_listener.classify_voice_meta_command("silencio"), "stop_speaking")
        self.assertIsNone(wake_listener.classify_voice_meta_command("qué es el tensor de Cauchy"))

        # 2. Expansión automática SOLO para elementos gráficos (no notas de texto planas)
        plain_text = "Repasemos [[Cuerpo-Real-vs-Ideal]] de forma intuitiva antes de pasar a ecuaciones."
        arts_plain = workspace_services.extract_stage_artifacts(plain_text)
        self.assertIsNone(arts_plain["suggested_stage"])
        self.assertIn("Cuerpo-Real-vs-Ideal", arts_plain["notes"])

        graphic_text = "Mira la ecuación:\n$$\\sigma_n = \\vec{s}_u \\cdot \\hat{u}$$"
        arts_gfx = workspace_services.extract_stage_artifacts(graphic_text)
        self.assertIsNotNone(arts_gfx["suggested_stage"])
        assert arts_gfx["suggested_stage"] is not None
        self.assertEqual(arts_gfx["suggested_stage"]["vista"], "formula")

        # 3. Voz rápida natural por defecto (+20%) + activación por voz desde reposo + supresión de eco + auto-reposo
        self.assertEqual(voice_service.DEFAULT_VOICE_RATE, "+20%")
        with tempfile.TemporaryDirectory() as td:
            prefs = Path(td) / "companion_prefs.json"
            bus = event_bus.EventBus()
            mon = event_bus.TelemetryMonitor(bus)
            rt = companion_app._SmokeMockRuntime(bus)
            state = companion_app.CompanionState(
                bus=bus,
                telemetry=mon,
                runtime=rt,
                prefs_path=prefs,
                enable_global_hotkey=False,
                enable_wake_listener=False,
            )
            sub_id, q = bus.subscribe()
            try:
                state.set_idle_sleep(30)
                self.assertEqual(state.idle_sleep_seconds, 30)

                # En modo Minimizada ("reposo"), decir "JADE" escucha ahí mismo sin agrandar la ventana
                state.enter_sleep(from_user=True)
                self.assertEqual(state.layout_mode, "reposo")
                state._on_voice_wake()
                self.assertEqual(state.layout_mode, "reposo")

                # Cambiar entre los 3 modos por voz: Normal -> Ampliada -> Minimizada
                state._on_voice_command("modo normal")
                self.assertEqual(state.layout_mode, "compact")
                state._on_voice_command("modo ampliada")
                self.assertEqual(state.layout_mode, "chat")

                # Supresión de eco mientras JADE habla
                state.set_speaking_state(True)
                self.assertTrue(state.wake_listener._is_suppressed())
                state.set_speaking_state(False)

                # Comando hablado vuelve a modo Minimizada
                state._on_voice_command("modo minimizada")
                self.assertEqual(state.layout_mode, "reposo")

                evs = []
                while not q.empty():
                    evs.append(q.get_nowait())
                self.assertTrue(any(ev == "voice_wake" for ev, _ in evs))
            finally:
                bus.unsubscribe(sub_id)
                state.stop_idle_monitor()
                state.stop_wake_listener()
                state.voice.shutdown()
                state.stop_hotkey()

    def test_companion_gemini_tts_y_rostro_minimalista(self) -> None:
        import base64
        import io
        import json
        import os
        import tempfile
        import urllib.error
        import wave
        from unittest import mock

        # 1. Empaquetado PCM crudo 24kHz -> RIFF/WAV válido y enmascarado seguro
        raw_pcm = b"\x00\x00\x10\x00\xf0\xff\x20\x00" * 60
        wav_blob = voice_service.pcm_to_wav_bytes(raw_pcm, sample_rate=24000)
        self.assertTrue(wav_blob.startswith(b"RIFF"))
        with wave.open(io.BytesIO(wav_blob), "rb") as wf:
            self.assertEqual(wf.getnchannels(), 1)
            self.assertEqual(wf.getsampwidth(), 2)
            self.assertEqual(wf.getframerate(), 24000)
            self.assertEqual(wf.readframes(wf.getnframes()), raw_pcm)

        self.assertEqual(voice_service.mask_api_key("AIzaSyFakeKey00009999"), "AIza…9999")
        self.assertIsNone(voice_service.mask_api_key(""))
        self.assertTrue(voice_service._gemini_endpoint_templates("AQ.FakeExpressKey")[0].startswith("https://aiplatform.googleapis.com/"))
        self.assertTrue(voice_service._gemini_endpoint_templates("AIzaFakeStudioKey")[0].startswith("https://generativelanguage.googleapis.com/"))

        # 2. Persistencia aislada de clave Gemini + auto-selección de gemini:Aoede + síntesis REST con fallback de modelo
        with tempfile.TemporaryDirectory() as td:
            prefs = Path(td) / "companion_prefs.json"
            secrets = Path(td) / "companion_secrets.json"
            fake_key = "AIzaSyFakeKey00009999"

            with mock.patch.dict(os.environ, {"GEMINI_API_KEY": "", "GOOGLE_API_KEY": ""}, clear=False):
                vs = voice_service.VoiceService(prefs_path=prefs, secrets_path=secrets)
                try:
                    st0 = vs.status()
                    self.assertFalse(st0["gemini_key_configured"])
                    self.assertEqual(st0["voice_id"], voice_service.DEFAULT_EDGE_FALLBACK_VOICE)

                    st1 = vs.set_gemini_api_key(fake_key)
                    self.assertTrue(st1["gemini_key_configured"])
                    self.assertEqual(st1["gemini_key_source"], "local")
                    self.assertEqual(st1["gemini_key_hint"], "AIza…9999")
                    self.assertEqual(st1["voice_id"], "gemini:Aoede")
                    self.assertNotIn(fake_key, json.dumps(st1))
                    self.assertTrue(secrets.is_file())
                    if prefs.is_file():
                        self.assertNotIn(fake_key, prefs.read_text(encoding="utf-8"))

                    # Mock HTTP: 1er modelo devuelve 404 -> cae a gemini-3.8-flash-tts y devuelve PCM -> WAV
                    seen_reqs = []

                    class _FakeResp:
                        def __init__(self, body_dict: dict) -> None:
                            self._raw = json.dumps(body_dict).encode("utf-8")

                        def read(self) -> bytes:
                            return self._raw

                        def __enter__(self):
                            return self

                        def __exit__(self, *args):
                            return False

                    def _fake_urlopen(req, timeout=12.0):
                        seen_reqs.append(req)
                        if "gemini-3.8-flash-lite-tts" in req.full_url:
                            raise urllib.error.HTTPError(
                                req.full_url,
                                404,
                                "Not Found",
                                hdrs={},
                                fp=io.BytesIO(b'{"error":{"message":"model not found"}}'),
                            )
                        return _FakeResp(
                            {
                                "candidates": [
                                    {
                                        "content": {
                                            "parts": [
                                                {
                                                    "inlineData": {
                                                        "mimeType": "audio/L16; rate=24000",
                                                        "data": base64.b64encode(raw_pcm).decode("ascii"),
                                                    }
                                                }
                                            ]
                                        }
                                    }
                                ]
                            }
                        )

                    with mock.patch("urllib.request.urlopen", side_effect=_fake_urlopen):
                        audio_bytes, ctype, engine = vs.synthesize_audio(
                            "Hola Yeltsin, probando Gemini.",
                            voice_id="gemini:Aoede",
                            rate="+20%",
                        )
                        self.assertEqual(engine, "gemini")
                        self.assertEqual(ctype, "audio/wav")
                        self.assertTrue(audio_bytes.startswith(b"RIFF"))
                        self.assertEqual(len(seen_reqs), 2)

                        # Verificar header x-goog-api-key y payload speechMetadata sin exponer clave en URL
                        ok_req = seen_reqs[1]
                        self.assertNotIn(fake_key, ok_req.full_url)
                        self.assertEqual(ok_req.get_header("X-goog-api-key"), fake_key)
                        sent_body = json.loads(ok_req.data.decode("utf-8"))
                        part0 = sent_body["contents"][0]["parts"][0]
                        self.assertIn("speechMetadata", part0)
                        self.assertEqual(
                            sent_body["generationConfig"]["speechConfig"]["voiceConfig"]["prebuiltVoiceConfig"]["voiceName"],
                            "Aoede",
                        )

                        # Caché en memoria evita repetir llamada HTTP
                        audio2, _, engine2 = vs.synthesize_audio(
                            "Hola Yeltsin, probando Gemini.",
                            voice_id="gemini:Aoede",
                            rate="+20%",
                        )
                        self.assertEqual(engine2, "gemini")
                        self.assertEqual(audio2, audio_bytes)
                        self.assertEqual(len(seen_reqs), 2)

                    # Borrar clave elimina el archivo de secretos
                    st_cleared = vs.set_gemini_api_key("")
                    self.assertFalse(st_cleared["gemini_key_configured"])
                    self.assertFalse(secrets.exists())
                finally:
                    vs.shutdown()

        # 3. Minimalismo visual: solo rostro geométrico (sin cuerpo/torso) y tamaño compacto restaurado
        self.assertEqual(companion_app.LAYOUT_SIZES["compact"], (368, 344))
        html_txt = (companion_app.UI_DIR / "index.html").read_text(encoding="utf-8")
        js_txt = (companion_app.UI_DIR / "app.js").read_text(encoding="utf-8")
        self.assertIn('id="jadeCanvas" width="260" height="156"', html_txt)
        self.assertIn('id="geminiKeyInput"', html_txt)
        self.assertNotIn("torsoGrad", js_txt)

    def test_companion_estados_formula_grafica_y_ampliada(self) -> None:
        import tempfile

        # 1. Detección de solicitudes gráficas y herramientas internas (JADE Gráfica)
        req_sch = workspace_services.detect_graphic_request("Hazme un esquema interactivo de una viga simplemente apoyada")
        self.assertIsNotNone(req_sch)
        assert req_sch is not None
        self.assertEqual(req_sch["kind"], "esquema")
        self.assertTrue(req_sch["working_speech"])
        self.assertTrue(req_sch["ready_speech"])

        req_anim = workspace_services.detect_graphic_request("Genera una animación en Manim del círculo de Mohr")
        self.assertIsNotNone(req_anim)
        assert req_anim is not None
        self.assertEqual(req_anim["kind"], "animacion")

        req_img = workspace_services.detect_graphic_request("Grafícame esa función en una imagen")
        self.assertIsNotNone(req_img)
        assert req_img is not None
        self.assertEqual(req_img["kind"], "imagen")

        self.assertIsNone(workspace_services.detect_graphic_request("¿Qué es una gráfica en matemáticas?"))

        tool_sch = workspace_services.detect_graphic_tool_call("run_command", {"CommandLine": "python empaquetar_html.py --tema viga"})
        self.assertIsNotNone(tool_sch)
        assert tool_sch is not None
        self.assertEqual(tool_sch["kind"], "esquema")

        tool_anim = workspace_services.detect_graphic_tool_call("run_command", {"CommandLine": "manim -ql escena.py"})
        self.assertIsNotNone(tool_anim)
        assert tool_anim is not None
        self.assertEqual(tool_anim["kind"], "animacion")

        # 2. Continuidad de fórmula por tema y cierre automático al cambiar de tema (JADE Normal)
        sig = workspace_services.extract_topic_signature(
            "Muéstrame la fórmula de pandeo de Euler para una columna",
            "La carga crítica de pandeo de Euler relaciona elasticidad $E$, inercia $I$ y longitud efectiva $KL$.",
            formula_latex=r"P_{cr} = \frac{\pi^2 E I}{(K L)^2}",
            tema_slug="Pandeo-Euler",
        )
        self.assertIn("pandeo", sig["tokens"])
        self.assertIn("euler", sig["tokens"])

        # Seguimientos del mismo tema -> mantener fórmula visible
        same1 = workspace_services.evaluate_formula_continuity(
            sig,
            "¿Qué significa la E aquí?",
            "Aquí E es el módulo de elasticidad del material de la columna.",
        )
        self.assertTrue(same1["keep"])
        self.assertFalse(same1["topic_changed"])

        same2 = workspace_services.evaluate_formula_continuity(
            sig,
            "¿Y si se duplica la longitud de la columna?",
            "Si duplicas la longitud L, la carga crítica de pandeo cae a la cuarta parte.",
        )
        self.assertTrue(same2["keep"])
        self.assertFalse(same2["topic_changed"])

        same3 = workspace_services.evaluate_formula_continuity(
            sig,
            "Ponme un ejemplo sencillo",
            "Imagina una regla de plástico comprimida axialmente hasta pandear.",
        )
        self.assertTrue(same3["keep"])

        # Cambios de tema (explícitos e implícitos) -> cerrar fórmula y volver al rostro
        switch_explicit = workspace_services.evaluate_formula_continuity(
            sig,
            "Cambiemos de tema, hablemos de matrices",
            "Claro, una matriz organiza transformaciones lineales en filas y columnas.",
        )
        self.assertFalse(switch_explicit["keep"])
        self.assertTrue(switch_explicit["topic_changed"])

        switch_implicit = workspace_services.evaluate_formula_continuity(
            sig,
            "Explícame la segunda ley de Newton",
            "La fuerza neta sobre una partícula es proporcional a su aceleración y masa.",
        )
        self.assertFalse(switch_implicit["keep"])
        self.assertTrue(switch_implicit["topic_changed"])

        switch_thanks = workspace_services.evaluate_formula_continuity(
            sig,
            "Ya entendí, gracias",
            "¡Excelente! Cuando quieras seguimos con otro tema.",
        )
        self.assertFalse(switch_thanks["keep"])
        self.assertTrue(switch_thanks["topic_changed"])

        switch_dismiss = workspace_services.evaluate_formula_continuity(
            sig,
            "Quita la fórmula",
            "Listo, volvemos al rostro.",
        )
        self.assertFalse(switch_dismiss["keep"])
        self.assertTrue(switch_dismiss["topic_changed"])

        # 3. Comandos de 3 modos por voz o texto (Minimizada / Normal / Ampliada) sin falsos positivos matemáticos
        for phrase, exp_mode, exp_rem in (
            ("modo minimizada", "reposo", ""),
            ("Minimízate por favor", "reposo", ""),
            ("ponte pequeña", "reposo", ""),
            ("modo normal", "compact", ""),
            ("Normal", "compact", ""),
            ("vuelve a modo normal", "compact", ""),
            ("modo ampliada", "chat", ""),
            ("Amplíate", "chat", ""),
            ("modo ampliada gráfica", "split", ""),
            ("en modo minimizada dame la fórmula de Euler", "reposo", "dame la fórmula de Euler"),
            ("ponte ampliada y explícame el tensor de Cauchy", "chat", "explícame el tensor de Cauchy"),
        ):
            cmd = workspace_services.classify_mode_command(phrase)
            self.assertIsNotNone(cmd, f"No reconoció comando de modo: {phrase}")
            assert cmd is not None
            self.assertEqual(cmd["mode"], exp_mode, f"Modo incorrecto para: {phrase}")
            self.assertEqual(cmd["remainder"], exp_rem, f"Resto incorrecto para: {phrase}")

        for non_cmd in (
            "¿Qué es el esfuerzo normal?",
            "Calcula el vector normal del plano",
            "Fuerza normal en un plano inclinado",
            "Distribución normal estándar",
            "Minimiza la función f(x) = x^2 - 4x",
        ):
            self.assertIsNone(
                workspace_services.classify_mode_command(non_cmd),
                f"Falso positivo de modo en pregunta matemática: {non_cmd}",
            )

        # 4. Integración con runtime + acción dismiss_formula + layout horizontal y Minimizada con fórmula
        self.assertGreater(companion_app.LAYOUT_SIZES["chat"][0], companion_app.LAYOUT_SIZES["chat"][1])
        self.assertGreater(companion_app.LAYOUT_SIZES["split"][0], companion_app.LAYOUT_SIZES["split"][1])
        self.assertEqual(companion_app.LAYOUT_SIZES["reposo"], (276, 118))

        html_txt = (companion_app.UI_DIR / "index.html").read_text(encoding="utf-8")
        css_txt = (companion_app.UI_DIR / "styles.css").read_text(encoding="utf-8")
        js_txt = (companion_app.UI_DIR / "app.js").read_text(encoding="utf-8")

        self.assertIn('id="inlineFormulaPane"', html_txt)
        self.assertIn('id="minFormulaView"', html_txt)
        self.assertIn('id="minFaceView"', html_txt)
        self.assertIn('id="sideColumn"', html_txt)
        self.assertIn('id="chatSideView"', html_txt)
        self.assertIn(">Minimizada<", html_txt)
        self.assertIn(">Normal<", html_txt)
        self.assertIn(">Ampliada<", html_txt)
        self.assertIn('body[data-layout="compact"][data-inline-formula="true"] .compact-hero', css_txt)
        self.assertIn('body[data-layout="reposo"][data-inline-formula="true"] .min-face-view', css_txt)
        self.assertNotIn("grid-template-rows: minmax(200px, 45%) 1fr", css_txt)
        self.assertIn("graphic_job_start", js_txt)
        self.assertIn("graphic_job_ready", js_txt)
        self.assertIn("presentFormulaContextual", js_txt)

        with tempfile.TemporaryDirectory() as td:
            prefs = Path(td) / "companion_prefs.json"
            bus = event_bus.EventBus()
            mon = event_bus.TelemetryMonitor(bus)
            rt = agent_runtime.AgyCliRuntime(bus, mon)
            state = companion_app.CompanionState(
                bus=bus,
                telemetry=mon,
                runtime=rt,
                prefs_path=prefs,
                enable_global_hotkey=False,
                enable_wake_listener=False,
            )
            try:
                f_show, _ = rt._resolve_formula_and_graphic_state(
                    user_text="Dame la fórmula del esfuerzo normal",
                    reply_text="El esfuerzo normal es:\n$$\\sigma_n = \\vec{s}_u \\cdot \\hat{u}$$",
                    artifacts=workspace_services.extract_stage_artifacts("$$\\sigma_n = \\vec{s}_u \\cdot \\hat{u}$$"),
                    pres_override=None,
                    graphic_job=None,
                )
                self.assertEqual(f_show["action"], "show")
                self.assertIsNotNone(rt._active_formula_topic)

                res_dis = companion_app._handle_action(state, {"action": "dismiss_formula", "payload": {}})
                self.assertTrue(res_dis["ok"])
                self.assertIsNone(rt._active_formula_topic)
            finally:
                state.voice.shutdown()
                state.stop_hotkey()


class TestOptimizacionObsidianPDFFormulas(unittest.TestCase):
    def test_rag_v2_busqueda_diacriticos_formulas_y_paginas(self) -> None:
        # 1. Términos profundos en Contenido/ (antes 0 hits por truncamiento y solo 280 chars)
        hits_trid = indexar_boveda.buscar_en_indice("tridilosa", limite=3)
        self.assertTrue(any(h["slug"] == "Castillo-1997-Contenido" for h in hits_trid))

        hits_inv = indexar_boveda.buscar_en_indice("invariantes", limite=3)
        self.assertGreaterEqual(len(hits_inv), 1)

        # 2. Búsqueda por página > 11 en libro físico (antes invisible por headings[:25])
        hits_p15 = indexar_boveda.buscar_en_indice("Castillo p. 15", limite=3)
        self.assertEqual(hits_p15[0]["slug"], "Castillo-1997-Contenido")
        self.assertTrue(any(15 in (s.get("pagina") or []) for s in hits_p15[0]["secciones_relevantes"]))

        # 3. Equivalencia matemática Unicode <-> LaTeX (σ_n debe encontrar Glosario y Fórmulas)
        hits_sn = indexar_boveda.buscar_en_indice("σ_n", limite=5)
        slugs_sn = {h["slug"] for h in hits_sn}
        self.assertIn("Glosario-y-Simbologia", slugs_sn)
        self.assertTrue(any(s.startswith("Formula-") for s in slugs_sn))

        # 4. Búsqueda insensible a tildes + filtros por tipo y materia
        hits_calc = indexar_boveda.buscar_en_indice("calculo diferencial", materia="calculo", limite=5)
        self.assertTrue(all("calculo" in verificar_formulas.normalizar_texto_busqueda(h["materia"]) for h in hits_calc))

        hits_f = indexar_boveda.buscar_en_indice("esfuerzo cortante", tipo="formula", limite=3)
        self.assertTrue(hits_f and all(h["tipo"] == "formula" for h in hits_f))

    def test_extraer_indice_offset_exacto_y_leer_pdf(self) -> None:
        import tempfile

        pdf = WORKSPACE_ROOT / "libros" / "Matemáticas 1, Cálculo Diferencial - Dennis G. Zill, Warren S. Wright.pdf"
        info = extraer_indice.extraer_indice(str(pdf))
        self.assertEqual(info["offset_pdf_estimado"], 27)
        self.assertEqual(info["offset_confianza"], "alta")

        with tempfile.TemporaryDirectory() as td:
            res = leer_pdf.extraer_paginas_pdf(
                pdf,
                paginas_libro=[1, 12],
                render="auto",
                dpi=150,
                out_dir=Path(td),
            )
            self.assertEqual(res["offset_usado"], 27)
            p1, p12 = res["paginas"]
            self.assertEqual(p1["pagina_pdf"], 28)
            self.assertEqual(p1["riesgo_formulas"], "bajo")
            self.assertIsNone(p1["png_renderizado"])

            self.assertEqual(p12["pagina_pdf"], 39)
            self.assertEqual(p12["riesgo_formulas"], "alto")
            self.assertIsNotNone(p12["png_renderizado"])
            self.assertTrue(Path(p12["png_renderizado"]).is_file())

        busq = leer_pdf.buscar_en_pdf(pdf, "regla de la cadena", max_hits=5)
        self.assertTrue(any(h["pagina_pdf"] == 196 and h["pagina_libro"] == 169 for h in busq["hits"]))
        self.assertTrue(all(h["pagina_libro"] is None or h["pagina_libro"] >= 1 for h in busq["hits"]))

    def test_ingestar_pagina_fotos_y_idempotencia(self) -> None:
        import tempfile
        import cv2
        import numpy as np

        with tempfile.TemporaryDirectory() as td:
            tmp_dir = Path(td)

            # 1. Preprocesamiento de foto sintética de doble página con sombra de lomo + zoom de fórmula
            img = np.full((600, 960, 3), 232, dtype=np.uint8)
            img[:, 468:492] = 90  # Lomo oscuro central
            cv2.putText(img, "s_n = s_u . u", (80, 260), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (25, 25, 25), 2)
            cv2.putText(img, "det(S - sI) = 0", (540, 260), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (25, 25, 25), 2)
            foto_path = tmp_dir / "doble_pag.png"
            cv2.imwrite(str(foto_path), img)

            prep = ingestar_pagina.preparar_foto_libro(
                foto_path,
                out_dir=tmp_dir / "prep",
                dividir_doble="auto",
                zoom_region=(0.05, 0.3, 0.95, 0.6),
            )
            self.assertTrue(prep["doble_pagina_detectada"])
            self.assertEqual(len(prep["salidas"]), 2)
            for s in prep["salidas"]:
                self.assertTrue(Path(s["archivo"]).is_file())
                self.assertTrue(Path(s["zoom_archivo"]).is_file())

            # 2. Archivado idempotente, rechazo de duplicados, validación LaTeX y reemplazo
            contenido_md = tmp_dir / "Libro-Contenido.md"
            ficha_md = tmp_dir / "Libro-Ficha.md"
            ficha_md.write_text(
                "---\ntipo: ficha-libro\nmateria: Resistencia de Materiales\nultima_pagina_archivada: 20\n---\n\n# Ficha\n",
                encoding="utf-8",
            )
            ok1 = ingestar_pagina.anexar_pagina_contenido(
                contenido_md,
                pagina=21,
                contenido_md="El esfuerzo principal cumple:\n$$\\det(S - \\sigma I) = 0 \\qquad (7.5)$$",
                capitulo="Capítulo 1: El esfuerzo",
                ficha_libro=ficha_md,
                reconstruir_indice=False,
            )
            self.assertTrue(ok1["ok"])
            self.assertEqual(ok1["ultima_pagina_archivada"], 21)
            self.assertTrue(ok1["ficha_actualizada"])

            dup = ingestar_pagina.anexar_pagina_contenido(
                contenido_md,
                pagina=21,
                contenido_md="Duplicado no permitido",
                reconstruir_indice=False,
            )
            self.assertFalse(dup["ok"])
            self.assertTrue(dup["duplicado"])

            bad_latex = ingestar_pagina.anexar_pagina_contenido(
                contenido_md,
                pagina=22,
                contenido_md="Fórmula rota: $$\\frac{a}{b$$",
                reconstruir_indice=False,
            )
            self.assertFalse(bad_latex["ok"])
            self.assertTrue(bad_latex["latex_errors"])

            rep = ingestar_pagina.anexar_pagina_contenido(
                contenido_md,
                pagina=21,
                contenido_md="Texto corregido con $\\sigma_1 \\ge \\sigma_2 \\ge \\sigma_3$.",
                reemplazar=True,
                reconstruir_indice=False,
            )
            self.assertTrue(rep["ok"])
            self.assertEqual(rep["accion"], "reemplazado")
            self.assertEqual(ingestar_pagina.estado_archivo_contenido(contenido_md)["paginas_archivadas"], [21])

    def test_verificar_formulas_latex_sympy_y_yaml_utils(self) -> None:
        # 1. Bóveda real limpia de errores LaTeX
        self.assertEqual(verificar_formulas.auditar_latex_boveda(), [])

        # 2. Detección de errores sintéticos (ignorando bloques de código y \$ escapado)
        texto_malo = (
            "Precio \\$100 ok.\n"
            "```python\n$no_es_latex = {1\n```\n"
            "Inline roto: $x + 1\n"
            "Llaves rotas: $$\\frac{1{2}$$\n"
            "Entorno roto: $$\\begin{bmatrix} 1 \\end{pmatrix}$$\n"
            "Left sin right: $$\\left( x + 1 )$$\n"
            "OCR prime: $$f¿(x) = 2x$$\n"
            "Unicode prohibido: $$x₁ + x₂$$\n"
        )
        errs = verificar_formulas.auditar_latex_texto(texto_malo, archivo="test.md")
        codigos = {e["codigo"] for e in errs}
        self.assertIn("LATEX_INLINE_SIN_CERRAR", codigos)
        self.assertIn("LATEX_LLAVES_DESBALANCEADAS", codigos)
        self.assertIn("LATEX_ENTORNO_DESBALANCEADO", codigos)
        self.assertIn("LATEX_LEFT_RIGHT_DESBALANCEADO", codigos)
        self.assertIn("LATEX_ARTEFACTO_OCR", codigos)
        self.assertIn("LATEX_UNICODE_PROHIBIDO", codigos)

        # 3. Verificación simbólica de igualdades y erratas con SymPy
        self.assertTrue(verificar_formulas.verificar_igualdad_sympy("(x + 1)^2", "x^2 + 2x + 1")["equivalente"])
        self.assertFalse(verificar_formulas.verificar_igualdad_sympy("(1 + x)^3", "1 + 3x + 3x^2 + 3^3")["equivalente"])

        # 4. YAML con listas en bloque y floats
        md_yaml = "---\ntipo: concepto\nvalor: 2.5\nlista:\n  - uno\n  - dos\n---\n\n# Cuerpo\n"
        meta, body = yaml_utils.parse_frontmatter(md_yaml)
        self.assertEqual(meta["valor"], 2.5)
        self.assertEqual(meta["lista"], ["uno", "dos"])
        self.assertIn("# Cuerpo", body)

    def test_autonomia_mocs_erratas_y_plan_hoy(self) -> None:
        # 1. Prerrequisitos recursivos en cascada (3 niveles)
        estado_dag = {
            "temas": {
                "Base": {"nivel_dominio": 2, "prerrequisitos": []},
                "Medio": {"nivel_dominio": 0, "prerrequisitos": ["Base"]},
                "Avanzado": {"nivel_dominio": 0, "prerrequisitos": ["Medio"]},
            }
        }
        chk = jade_state.verificar_prerrequisitos(estado_dag, "Avanzado", umbral=3, recursivo=True)
        self.assertFalse(chk["listo"])
        self.assertEqual(chk["orden_estudio_sugerido"], ["Base", "Medio", "Avanzado"])

        # 2. Planificador diario plan-hoy con libros + vencimientos + errores
        estado_real = jade_state.cargar_estado()
        jade_state.sincronizar_desde_boveda(estado_real)
        plan = jade_state.generar_plan_hoy(estado_real, fecha=dt.date(2026, 11, 20))
        self.assertIn("repasos_urgentes", plan)
        self.assertIn("avance_libros", plan)
        self.assertTrue(any(lb["slug"].startswith("Castillo") and lb["siguiente_pagina"] == 21 for lb in plan["avance_libros"]))
        self.assertTrue(any(lb["slug"].startswith("Zill") and lb["offset_pdf"] == 27 for lb in plan["avance_libros"]))

        # 3. Artefactos autónomos de bóveda (MOCs, Erratas, Bases 5 vistas, 0 huérfanos, 0 warnings)
        sync_res = indexar_boveda.sincronizar_artefactos_boveda()
        self.assertGreaterEqual(len(sync_res["mocs"]), 2)
        rep = indexar_boveda.auditar_boveda(estricto=True)
        self.assertTrue(rep["ok"], f"Auditoría falló: {rep}")
        self.assertEqual(rep["unused_assets"], [])
        self.assertEqual(rep["orphan_notes"], [])
        self.assertEqual(rep["latex_errors"], [])
        self.assertEqual(rep["warnings"], [])

    def test_evolucion_fsrs_dag_sqlite_universal_y_mcp(self) -> None:
        import math
        import jade_mcp_server

        # 1. FSRS DSR + Propagación automática de crédito implícito (FIRe) en el DAG
        hoy = dt.date(2026, 11, 21)
        estado_fire = {
            "temas": {
                "Base": {
                    "nivel_dominio": 3,
                    "intervalo_dias": 4,
                    "estabilidad_fsrs": 4.0,
                    "ultimo_repaso": "2026-11-17",
                    "proximo_repaso": "2026-11-21",
                    "prerrequisitos": [],
                },
                "Medio": {
                    "nivel_dominio": 3,
                    "intervalo_dias": 4,
                    "estabilidad_fsrs": 4.0,
                    "ultimo_repaso": "2026-11-17",
                    "proximo_repaso": "2026-11-21",
                    "prerrequisitos": ["Base"],
                },
                "Avanzado": {
                    "nivel_dominio": 2,
                    "intervalo_dias": 1,
                    "estabilidad_fsrs": 1.0,
                    "ultimo_repaso": "2026-11-20",
                    "proximo_repaso": "2026-11-21",
                    "prerrequisitos": ["Medio"],
                },
            }
        }
        # Curva FSRS: en t == S (4 días), la retención R(t) debe ser exactamente 0.90
        self.assertAlmostEqual(
            jade_state.calcular_retencion_fsrs(estado_fire["temas"]["Medio"], hoy),
            0.90,
            places=3,
        )
        prop_ok = jade_state.propagar_credito_implicito_dag(estado_fire, "Avanzado", calidad=5, fecha=hoy)
        slugs_acred = {a["slug"]: a for a in prop_ok["acreditados"]}
        self.assertIn("Medio", slugs_acred)
        self.assertIn("Base", slugs_acred)
        self.assertEqual(slugs_acred["Medio"]["credito"], 0.5)
        self.assertEqual(slugs_acred["Base"]["credito"], 0.25)
        self.assertGreater(estado_fire["temas"]["Medio"]["proximo_repaso"], hoy.isoformat())
        self.assertGreater(estado_fire["temas"]["Medio"]["estabilidad_fsrs"], 4.0)

        # 2. Indexación incremental O(1) + SQLite FTS5
        idx1 = indexar_boveda.construir_indice_semantico(forzar_completo=True)
        self.assertGreater(idx1["archivos_reparseados"], 0)
        idx2 = indexar_boveda.construir_indice_semantico(forzar_completo=False)
        self.assertEqual(idx2["archivos_reparseados"], 0)
        self.assertEqual(idx2["archivos_reutilizados"], idx2["total_documentos"])

        fts_hits = indexar_boveda.consultar_fts_sqlite("tetraedro cauchy", limite=5)
        self.assertTrue(any("Cauchy" in h["slug"] or "Esfuerzo" in h["slug"] for h in fts_hits))

        # 3. Nuevos generadores estructurales (Círculo de Mohr 2D + Viga Isostática)
        ej_mohr = banco_ejercicios.generar_ejercicio("circulo_mohr_2d", seed=11)
        sol_m = ej_mohr["solucion"]
        self.assertTrue(verificar_respuesta.verificar(ej_mohr, sol_m)["correcto"])
        r_bad = math.hypot(
            ej_mohr["datos"]["sigma_x"] - ej_mohr["datos"]["sigma_y"],
            ej_mohr["datos"]["tau_xy"],
        )
        res_trampa_m = verificar_respuesta.verificar(ej_mohr, {**sol_m, "tau_max": r_bad})
        self.assertEqual(res_trampa_m["codigo_error"], "ERROR_RADIO_SIN_MITAD")

        ej_viga = banco_ejercicios.generar_ejercicio("viga_isostatica", seed=5)
        sol_v = ej_viga["solucion"]
        self.assertTrue(verificar_respuesta.verificar(ej_viga, sol_v)["correcto"])
        L_v = ej_viga["datos"]["L"]
        w_v = ej_viga["datos"]["w"]
        P_v = ej_viga["datos"]["P"]
        m_emp = (w_v * L_v**2) / 12.0 + (P_v * L_v) / 4.0
        res_trampa_v = verificar_respuesta.verificar(ej_viga, {**sol_v, "M_max": m_emp})
        self.assertEqual(res_trampa_v["codigo_error"], "ERROR_FORMULA_MOMENTO_APOYOS")

        # 4. Conversión dimensional física + Verificador universal declarativo
        ok_conv, val_mpa, _ = verificar_respuesta.convertir_unidad_fisica(25000.0, "kPa", "MPa")
        self.assertTrue(ok_conv)
        self.assertAlmostEqual(val_mpa or 0.0, 25.0, places=5)

        ej_univ = {
            "tipo": "universal_simbolico",
            "unidades": "MPa",
            "solucion": {
                "expresion": "P * L^3 / (48 * E * I)",
                "trampas": {
                    "ERROR_EMPOTRADA": {
                        "expresion": "P * L^3 / (192 * E * I)",
                        "pista": "Usaste el coeficiente 1/192 de viga biempotrada en lugar de 1/48.",
                    }
                },
            },
        }
        self.assertTrue(
            verificar_respuesta.verificar(ej_univ, {"expresion": "(P*L**3)/(48*E*I)"})["correcto"]
        )
        self.assertEqual(
            verificar_respuesta.verificar(ej_univ, {"expresion": "P*L^3/(192*E*I)"})["codigo_error"],
            "ERROR_EMPOTRADA",
        )
        self.assertEqual(
            verificar_respuesta.verificar(ej_univ, {"expresion": "-P*L^3/(48*E*I)"})["codigo_error"],
            "ERROR_SIGNO",
        )
        self.assertEqual(
            verificar_respuesta.verificar(ej_univ, {"expresion": "P*L^3/(24*E*I)"})["codigo_error"],
            "ERROR_ESCALA_O_FACTOR",
        )

        # 5. Servidor FastMCP en memoria
        srv = jade_mcp_server.crear_servidor_mcp()
        self.assertIsNotNone(srv)
        plan_mcp = jade_mcp_server.tool_plan_hoy()
        self.assertIn("total_repasos_vencidos", plan_mcp)

    def test_arquitectura_pkm_aliases_plantillas_y_moc_personajes(self) -> None:
        from jade_config import INDICE_SEMANTICO_JSON, MATERIAS_DIR, PLANTILLAS_VAULT_DIR, TMP_DIR, VAULT_ROOT

        # 1. Caché JSON RAG fuera de la bóveda OneDrive (en _tmp/)
        self.assertEqual(INDICE_SEMANTICO_JSON.parent, TMP_DIR)
        self.assertFalse((VAULT_ROOT / "Conocimiento" / "_indice_semantico.json").exists())

        # 2. Búsqueda semántica por aliases (JSON + SQLite FTS5)
        hits_eig = indexar_boveda.buscar_en_indice("eigenvalores", limite=3)
        self.assertTrue(any("Principales" in h["slug"] for h in hits_eig))
        hits_tfc = indexar_boveda.buscar_en_indice("TFC", limite=3)
        self.assertEqual(hits_tfc[0]["slug"], "Subtangente-y-Teorema-Fundamental-de-Barrow")
        fts_eig = indexar_boveda.consultar_fts_sqlite("eigenvalores", limite=5)
        self.assertTrue(any("Principales" in h["slug"] for h in fts_eig))

        # 3. Plantillas maestras dentro de la bóveda excluidas del índice y auditoría
        self.assertTrue(PLANTILLAS_VAULT_DIR.is_dir())
        self.assertGreaterEqual(len(list(PLANTILLAS_VAULT_DIR.glob("Plantilla-*.md"))), 6)
        idx = indexar_boveda.construir_indice_semantico(forzar_completo=False)
        self.assertFalse(any("_Plantillas" in d["ruta"] for d in idx["documentos"]))

        # 4. MOC-Personajes autogenerado y Glosario convertido en hub con YAML y enlaces
        self.assertTrue((MATERIAS_DIR / "MOC-Personajes.md").is_file())
        glos_txt = (VAULT_ROOT / "Conocimiento" / "Glosario-y-Simbologia.md").read_text(encoding="utf-8")
        glos_meta, glos_body = yaml_utils.parse_frontmatter(glos_txt)
        self.assertEqual(glos_meta.get("tipo"), "glosario")
        self.assertIn("[[Castillo-1997-Resistencia-de-Materiales]]", glos_body)

    def test_sinapsis_busqueda_hibrida_frontera_y_pdfs(self) -> None:
        import jade_mcp_server
        import jade_sinapsis
        from jade_config import MOC_SINAPSIS_MD

        # 1. Red sináptica interdisciplinaria y MOC-Sinapsis
        red = jade_sinapsis.construir_red_sinaptica()
        self.assertGreaterEqual(red["resumen"]["puentes_inter_materia_explicitos"], 5)
        self.assertGreaterEqual(red["resumen"]["puentes_inter_materia_latentes"], 5)
        moc_sin = jade_sinapsis.generar_moc_sinapsis()
        self.assertEqual(moc_sin, MOC_SINAPSIS_MD)
        self.assertTrue(MOC_SINAPSIS_MD.is_file())

        rutas = jade_sinapsis.encontrar_ruta_sinaptica("Estática", "Cálculo Diferencial", top_k=2)
        self.assertTrue(rutas["ok"])
        self.assertGreaterEqual(len(rutas["rutas"]), 1)

        # 2. Búsqueda híbrida semántica (paráfrasis sin palabra exacta) + expansión 1-hop + trazabilidad
        hits_sem = indexar_boveda.buscar_en_indice(
            "mover una fuerza sobre la misma linea de accion sin alterar el equilibrio",
            tipo="concepto",
            limite=3,
        )
        self.assertTrue(len(hits_sem) >= 1)
        self.assertEqual(hits_sem[0]["slug"], "Transmisibilidad-y-Operaciones-Elementales")
        self.assertIn("contexto_sinaptico", hits_sem[0])
        self.assertIn("cita_trazable", hits_sem[0])
        self.assertIn("estado_epistemico", hits_sem[0])

        # 3. Biblioteca PDF indexada en SQLite y respeto estricto de la frontera 'solo_estudiado'
        hits_shames = indexar_boveda.buscar_en_indice(
            "centroid first moment area",
            libro="Shames",
            limite=3,
        )
        self.assertTrue(any(h["tipo"] == "pagina-pdf" for h in hits_shames))
        self.assertTrue(all(h["estado_epistemico"] == "biblioteca_no_cursada" for h in hits_shames if h["tipo"] == "pagina-pdf"))

        hits_shames_est = indexar_boveda.buscar_en_indice(
            "centroid first moment area",
            libro="Shames",
            solo_estudiado=True,
            limite=3,
        )
        self.assertEqual(hits_shames_est, [])

        # 4. Consolidación multi-capítulo de libros físicos y MCP sináptico
        est_torres = ingestar_pagina.estado_libro_multicapitulo("Torres-1975")
        self.assertGreaterEqual(est_torres["total_archivos_capitulo"], 2)
        self.assertEqual(est_torres["ultima_pagina_global"], 78)
        self.assertEqual(est_torres["huecos_globales"], [])

        mcp_sin = jade_mcp_server.tool_sinapsis_conectar("Analisis-Infinitesimal-y-Tangentes")
        self.assertIn("puentes_inter_materia", mcp_sin)

    def test_autopilot_pdf_autoingesta_particion_fotos_y_hooks(self) -> None:
        import sqlite3
        import tempfile
        import pymupdf
        import hook_autopilot
        import jade_vectores_pdf

        with tempfile.TemporaryDirectory() as td:
            root_tmp = Path(td)
            libros_tmp = root_tmp / "libros"
            vault_tmp = root_tmp / "vault"
            vault_libros_tmp = vault_tmp / "Conocimiento" / "Libros"
            contenido_tmp = vault_libros_tmp / "Contenido"
            indice_tmp = vault_tmp / "00-Indice.md"
            db_tmp = root_tmp / "rag_test.sqlite"

            libros_tmp.mkdir(parents=True)
            contenido_tmp.mkdir(parents=True)
            indice_tmp.write_text("# JADE\n\n## Libros registrados\n", encoding="utf-8")

            # 1. Simular arrastrar un PDF nuevo sin tocar nada manualmente
            pdf_nuevo = libros_tmp / "Cálculo Integral Aplicado - Carlos Ruiz.pdf"
            doc = pymupdf.open()
            p0 = doc.new_page()
            p0.insert_text((72, 72), "Cálculo Integral Aplicado\nCopyright 2021 Carlos Ruiz")
            for num in range(1, 5):
                pg = doc.new_page()
                pg.insert_text((72, 40), str(num))
                pg.insert_text((72, 110), f"1.{num} Integral definida y teorema de Cavalieri en vigas con carga distribuida.")
            doc.save(str(pdf_nuevo))
            doc.close()

            res_pdf = jade_vectores_pdf.sincronizar_pdfs_sqlite(
                db_path=db_tmp,
                libros_dir=libros_tmp,
                vault_libros_dir=vault_libros_tmp,
                indice_md=indice_tmp,
                workspace_root=root_tmp,
            )
            self.assertEqual(len(res_pdf["auto_registrados"]), 1)
            reg_info = res_pdf["auto_registrados"][0]
            self.assertEqual(reg_info["materia"], "Cálculo Integral")
            self.assertTrue(Path(reg_info["ficha"]).is_file())
            self.assertIn(reg_info["slug"], indice_tmp.read_text(encoding="utf-8"))
            import contextlib

            with contextlib.closing(sqlite3.connect(str(db_tmp))) as conn:
                cnt = conn.execute("SELECT COUNT(*) FROM pdf_paginas_fts").fetchone()[0]
                self.assertGreaterEqual(cnt, 4)

            # 2. Simular ingesta de fotos: auto-YAML y auto-partición al llegar a >=45 páginas + capítulo nuevo
            ficha_fis = vault_libros_tmp / "Prueba-2020-Estatica.md"
            ficha_fis.write_text(
                "---\ntipo: ficha-libro\nmateria: Estática\nautores: Autor Prueba\nanio: 2020\nformato: fisico\npagina_actual_estudio: 0\nultima_pagina_archivada: 0\nestado_fuente: verificado\n---\n\n# Ficha\n",
                encoding="utf-8",
            )
            cont_vol1 = contenido_tmp / "Prueba-2020-Contenido.md"
            for pag_n in range(1, 46):
                r_anx = ingestar_pagina.anexar_pagina_contenido(
                    cont_vol1,
                    pagina=pag_n,
                    contenido_md=f"Equilibrio estático en página {pag_n}: $\\sum F_x = 0$.",
                    capitulo="Capítulo I: Fuerzas" if pag_n == 1 else None,
                    ficha_libro=ficha_fis,
                    reconstruir_indice=False,
                )
                self.assertTrue(r_anx["ok"])

            meta_v1, _ = yaml_utils.parse_frontmatter(cont_vol1.read_text(encoding="utf-8"))
            self.assertEqual(meta_v1["tipo"], "contenido-libro")
            self.assertEqual(meta_v1["rango_paginas"], "1–45")

            r_cap2 = ingestar_pagina.anexar_pagina_contenido(
                cont_vol1,
                pagina=46,
                contenido_md="Inicio del segundo capítulo: $\\sum M_O = 0$.",
                capitulo="Capítulo II: Momentos y Centroides",
                ficha_libro=ficha_fis,
                reconstruir_indice=False,
            )
            self.assertTrue(r_cap2["ok"])
            self.assertEqual(r_cap2["accion"], "particionado_y_creado")
            cont_vol2 = contenido_tmp / "Prueba-2020-Cap02-Contenido.md"
            self.assertTrue(cont_vol2.is_file())
            self.assertIn("[[Prueba-2020-Cap02-Contenido]]", ficha_fis.read_text(encoding="utf-8"))

            # 3. Autopilot hook: primera pasada sincroniza y segunda pasada responde en caché O(1)
            stamp_tmp = root_tmp / "autopilot_stamp.json"
            out_start = hook_autopilot.procesar_evento_autopilot({"hookEventName": "SessionStart"}, stamp_path=stamp_tmp)
            self.assertIn("injectSteps", out_start)
            fast_res = hook_autopilot.ejecutar_cascada_sincronizacion(stamp_path=stamp_tmp, forzar=False)
            self.assertTrue(fast_res["en_cache_o1"])
            out_stop = hook_autopilot.procesar_evento_autopilot({"hookEventName": "Stop"}, stamp_path=stamp_tmp)
            self.assertEqual(out_stop, {"decision": "allow"})


if __name__ == "__main__":
    unittest.main(verbosity=2)
