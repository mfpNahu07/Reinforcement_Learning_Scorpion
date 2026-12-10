import os
import sys
import math
import json
import asyncio
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
import numpy as np
from stable_baselines3 import PPO
from scorpion_env import ScorpionEnv

# Validar y forzar compatibilidad Unicode en consola Windows
if sys.platform == "win32":
    import codecs
    try:
        if sys.stdout.encoding and sys.stdout.encoding.lower() != 'utf-8':
            sys.stdout = codecs.getwriter('utf-8')(sys.stdout.buffer, 'strict')
    except Exception:
        pass

app = FastAPI()

# 1. Intentar cargar el modelo (priorizando best_model si existe)
best_model_path = os.path.join("models", "best_model.zip")
default_model_path = os.path.join("models", "scorpion_ppo_model.zip")
model_path = best_model_path if os.path.exists(best_model_path) else default_model_path

model = None
if os.path.exists(model_path):
    print(f"Cargando modelo PPO entrenado desde {model_path}...", flush=True)
    model = PPO.load(model_path, device="cpu")
    print(f"Modelo PPO ({os.path.basename(model_path)}) cargado exitosamente.\n", flush=True)
else:
    print(f"Advertencia: No se encontró el modelo en {model_path}.", flush=True)
    print("Se usarán acciones aleatorias como respaldo (stochastic fallback).\n", flush=True)

# 2. Interfaz Gráfica HTML5 con Tailwind CSS
html_content = """
<!DOCTYPE html>
<html lang="es">
<head>
    <meta charset="UTF-8">
    <title>Scorpion AI - Dashboard Robótico</title>
    <script src="https://cdn.tailwindcss.com"></script>
    <style>
        body { background-color: #0f172a; color: #f8fafc; font-family: 'Inter', sans-serif; }
        #canvas-container { display: flex; justify-content: center; align-items: center; }
        canvas { background-color: #1e293b; border: 2px solid #334155; border-radius: 0.5rem; box-shadow: 0 4px 6px -1px rgb(0 0 0 / 0.1); }
        .overlay { display: none; position: absolute; top: 0; left: 0; width: 100%; height: 100%; background: rgba(15, 23, 42, 0.88); justify-content: center; align-items: center; flex-direction: column; z-index: 50; }
        .overlay.active { display: flex; }
        .log-console { height: 160px; overflow-y: auto; background-color: #000; font-family: monospace; font-size: 0.9rem;}
        .log-console span.info { color: #3b82f6; }
        .log-console span.success { color: #22c55e; }
        .log-console span.warning { color: #f59e0b; }
    </style>
</head>
<body class="min-h-screen p-6 relative overflow-hidden">
    <!-- Pantalla de Inicio -->
    <div id="start-overlay" class="overlay active rounded-xl">
        <h2 class="text-6xl font-black mb-4 tracking-tight text-white">Modo Telemetría</h2>
        <p class="text-2xl text-slate-300 mb-8 font-light">Presiona para conectar y comenzar la simulación.</p>
        <button onclick="startSimulation()" class="px-8 py-4 bg-emerald-600 hover:bg-emerald-500 text-white font-bold rounded-xl shadow-lg transition-all transform hover:scale-105">
            Comenzar Simulación
        </button>
    </div>

    <!-- Pantalla de Fin de Partida -->
    <div id="end-overlay" class="overlay rounded-xl">
        <h2 id="end-title" class="text-6xl font-black mb-4 tracking-tight"></h2>
        <p id="end-subtitle" class="text-2xl text-slate-300 mb-8 font-light"></p>
        <button onclick="resetSimulation()" class="px-8 py-4 bg-indigo-600 hover:bg-indigo-500 text-white font-bold rounded-xl shadow-lg transition-all transform hover:scale-105">
            Lanzar Nuevo Episodio
        </button>
    </div>

    <header class="mb-6 text-center flex flex-col items-center">
        <h1 class="text-4xl font-extrabold text-transparent bg-clip-text bg-gradient-to-r from-cyan-400 to-indigo-400">
            Escorpión Luchador: Telemetría PPO
        </h1>
        <p class="text-slate-400 mt-2 font-medium">Control Cinemático Continuo en Tiempo Real</p>
        <button onclick="resetSimulation()" class="mt-3 px-4 py-1.5 bg-slate-800 hover:bg-slate-700 text-cyan-400 hover:text-cyan-300 border border-slate-600 text-sm font-semibold rounded-lg shadow transition-all flex items-center gap-2">
            <svg class="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M4 4v5h.582m15.356 2A8.001 8.001 0 004.582 9m0 0H9m11 11v-5h-.581m0 0a8.003 8.003 0 01-15.357-2m15.357 2H15"></path></svg>
            Nuevo Objetivo (Reiniciar)
        </button>
    </header>

    <div class="max-w-7xl mx-auto grid grid-cols-1 lg:grid-cols-3 gap-6 relative">
        
        <!-- Panel Izquierdo: Telemetría -->
        <div class="col-span-1 flex flex-col gap-4">
            <!-- Ángulos -->
            <div class="bg-slate-800 p-5 rounded-2xl shadow-xl border border-slate-700">
                <h3 class="text-lg font-semibold text-slate-200 mb-3 border-b border-slate-600 pb-2 flex items-center gap-2">
                    <svg class="w-5 h-5 text-indigo-400" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M19 11H5m14 0a2 2 0 012 2v6a2 2 0 01-2 2H5a2 2 0 01-2-2v-6a2 2 0 012-2m14 0V9a2 2 0 00-2-2M5 11V9a2 2 0 002-2m0 0V5a2 2 0 012-2h6a2 2 0 012 2v2M7 7h10"></path></svg>
                    Articulaciones
                </h3>
                <div class="flex justify-between mb-2">
                    <span class="text-slate-400">Hombro (θ₁)</span>
                    <span id="t-theta1" class="font-mono text-cyan-300 text-lg">0.0°</span>
                </div>
                <div class="flex justify-between">
                    <span class="text-slate-400">Codo (θ₂)</span>
                    <span id="t-theta2" class="font-mono text-blue-400 text-lg">0.0°</span>
                </div>
            </div>

            <!-- Torques -->
            <div class="bg-slate-800 p-5 rounded-2xl shadow-xl border border-slate-700">
                <h3 class="text-lg font-semibold text-slate-200 mb-3 border-b border-slate-600 pb-2 flex items-center gap-2">
                    <svg class="w-5 h-5 text-rose-400" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M13 10V3L4 14h7v7l9-11h-7z"></path></svg>
                    Fuerza Actuadores (Torque)
                </h3>
                <div class="mb-5">
                    <div class="flex justify-between text-sm mb-1">
                        <span class="text-slate-400">Hombro</span>
                        <span id="t-torque1" class="font-mono text-cyan-400 font-bold">0.00</span>
                    </div>
                    <div class="w-full bg-slate-900 rounded-full h-3 relative overflow-hidden">
                        <div id="bar-torque1" class="bg-cyan-500 h-3 rounded-full absolute top-0" style="width: 0%; left: 50%;"></div>
                        <div class="absolute w-0.5 h-3 bg-slate-600 left-1/2 top-0"></div>
                    </div>
                </div>
                <div>
                    <div class="flex justify-between text-sm mb-1">
                        <span class="text-slate-400">Codo</span>
                        <span id="t-torque2" class="font-mono text-blue-500 font-bold">0.00</span>
                    </div>
                    <div class="w-full bg-slate-900 rounded-full h-3 relative overflow-hidden">
                        <div id="bar-torque2" class="bg-blue-600 h-3 rounded-full absolute top-0" style="width: 0%; left: 50%;"></div>
                        <div class="absolute w-0.5 h-3 bg-slate-600 left-1/2 top-0"></div>
                    </div>
                </div>
            </div>

            <!-- Objetivo -->
            <div class="bg-slate-800 p-5 rounded-2xl shadow-xl border border-slate-700">
                <h3 class="text-lg font-semibold text-slate-200 mb-3 border-b border-slate-600 pb-2">Tracking Espacial</h3>
                <div class="flex justify-between mb-2 items-center">
                    <span class="text-slate-400">Distancia Euclidiana</span>
                    <span id="t-dist" class="font-mono text-rose-400 text-2xl font-bold tracking-tight">0.00</span>
                </div>
            </div>
        </div>

        <!-- Panel Central: Canvas y Logs -->
        <div class="col-span-1 lg:col-span-2 relative flex flex-col gap-4">
            <div id="canvas-container" class="w-full relative">
                <canvas id="simCanvas" width="800" height="450" class="w-full"></canvas>
            </div>
            
            <div class="bg-black/80 rounded-xl border border-slate-700 p-4 log-console shadow-inner" id="log-console">
                <span class="text-slate-500 block mb-2">--- Registro de Eventos ---</span>
            </div>
        </div>
    </div>

    <script>
        const canvas = document.getElementById('simCanvas');
        const ctx = canvas.getContext('2d');
        const W = canvas.width;
        const H = canvas.height;

        const SCALE = 10.0; 
        const OFFSET_X = W / 2;
        const OFFSET_Y = H - 50;

        function toPx(x, y) {
            return {
                cx: OFFSET_X + x * SCALE,
                cy: OFFSET_Y - y * SCALE
            };
        }

        function drawFrame(data) {
            ctx.clearRect(0, 0, W, H);
            
            // Grid de referencia
            ctx.strokeStyle = '#334155';
            ctx.lineWidth = 1;
            for(let i = 0; i <= W; i += 50) { 
                ctx.beginPath(); ctx.moveTo(i, 0); ctx.lineTo(i, H); ctx.stroke(); 
            }
            for(let j = 0; j <= H; j += 50) { 
                ctx.beginPath(); ctx.moveTo(0, j); ctx.lineTo(W, j); ctx.stroke(); 
            }

            // Suelo
            ctx.strokeStyle = '#475569';
            ctx.lineWidth = 3;
            ctx.beginPath();
            ctx.moveTo(0, OFFSET_Y);
            ctx.lineTo(W, OFFSET_Y);
            ctx.stroke();

            const pBase = toPx(0, 0);
            const pCodo = toPx(data.x_codo, data.y_codo);
            const pTip = toPx(data.x_tip, data.y_tip);
            const pTarget = toPx(data.target_x, data.target_y);

            // Diana objetivo
            ctx.beginPath();
            ctx.arc(pTarget.cx, pTarget.cy, 12, 0, 2 * Math.PI);
            ctx.fillStyle = 'rgba(225, 29, 72, 0.2)';
            ctx.fill();
            ctx.lineWidth = 2;
            ctx.strokeStyle = '#e11d48';
            ctx.stroke();
            
            ctx.beginPath();
            ctx.arc(pTarget.cx, pTarget.cy, 4, 0, 2 * Math.PI);
            ctx.fillStyle = '#e11d48';
            ctx.fill();
            
            ctx.beginPath();
            ctx.moveTo(pTarget.cx - 15, pTarget.cy); ctx.lineTo(pTarget.cx + 15, pTarget.cy);
            ctx.moveTo(pTarget.cx, pTarget.cy - 15); ctx.lineTo(pTarget.cx, pTarget.cy + 15);
            ctx.strokeStyle = 'rgba(225, 29, 72, 0.6)';
            ctx.stroke();

            // Segmento 1: Hombro
            ctx.beginPath();
            ctx.moveTo(pBase.cx, pBase.cy);
            ctx.lineTo(pCodo.cx, pCodo.cy);
            ctx.lineWidth = 14;
            ctx.lineCap = 'round';
            ctx.strokeStyle = '#0ea5e9';
            ctx.stroke();

            // Segmento 2: Codo
            ctx.beginPath();
            ctx.moveTo(pCodo.cx, pCodo.cy);
            ctx.lineTo(pTip.cx, pTip.cy);
            ctx.lineWidth = 10;
            ctx.strokeStyle = '#3b82f6';
            ctx.stroke();

            // Articulaciones
            ctx.beginPath(); ctx.arc(pBase.cx, pBase.cy, 12, 0, 2*Math.PI); 
            ctx.fillStyle = '#cbd5e1'; ctx.fill(); ctx.stroke();

            ctx.beginPath(); ctx.arc(pCodo.cx, pCodo.cy, 9, 0, 2*Math.PI); 
            ctx.fillStyle = '#f8fafc'; ctx.fill();

            ctx.beginPath(); ctx.arc(pTip.cx, pTip.cy, 6, 0, 2*Math.PI); 
            ctx.fillStyle = '#fde047'; ctx.fill();
        }

        function updateTelemetry(data) {
            const t1_deg = (data.theta1 * 180 / Math.PI).toFixed(1);
            const t2_deg = (data.theta2 * 180 / Math.PI).toFixed(1);
            document.getElementById('t-theta1').textContent = t1_deg + '°';
            document.getElementById('t-theta2').textContent = t2_deg + '°';

            document.getElementById('t-torque1').textContent = data.torque1.toFixed(3);
            document.getElementById('t-torque2').textContent = data.torque2.toFixed(3);
            
            const t1_pct = Math.abs(data.torque1) * 50;
            const b1 = document.getElementById('bar-torque1');
            b1.style.width = t1_pct + '%';
            b1.style.left = data.torque1 < 0 ? (50 - t1_pct) + '%' : '50%';

            const t2_pct = Math.abs(data.torque2) * 50;
            const b2 = document.getElementById('bar-torque2');
            b2.style.width = t2_pct + '%';
            b2.style.left = data.torque2 < 0 ? (50 - t2_pct) + '%' : '50%';

            document.getElementById('t-dist').textContent = data.distance.toFixed(3);
        }

        function logConsole(msg, type="info") {
            const consoleDiv = document.getElementById('log-console');
            const span = document.createElement('span');
            span.className = type + ' block';
            span.textContent = `> ${msg}`;
            consoleDiv.appendChild(span);
            consoleDiv.scrollTop = consoleDiv.scrollHeight;
        }

        let ws = null;
        
        function startSimulation() {
            document.getElementById('start-overlay').classList.remove('active');
            document.getElementById('end-overlay').classList.remove('active');
            
            if (ws && ws.readyState === WebSocket.OPEN) {
                ws.close();
            }

            const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
            const wsUrl = `${protocol}//${window.location.host}/ws`;
            ws = new WebSocket(wsUrl);

            ws.onopen = () => {
                logConsole("Conexión WebSocket establecida con el servidor de IA.", "success");
                logConsole("Iniciando episodio continuo...", "info");
            };

            ws.onmessage = (event) => {
                const data = JSON.parse(event.data);
                
                if (data.status === "running" || data.status === "ended") {
                    drawFrame(data);
                    updateTelemetry(data);
                    
                    if (data.status === "running" && data.step % 15 === 0) {
                        logConsole(`[Frame ${data.step}] Ajustando torques. Recompensa actual: ${data.reward.toFixed(2)}`);
                    }

                    if (data.status === "ended") {
                        const overlay = document.getElementById('end-overlay');
                        const title = document.getElementById('end-title');
                        const subtitle = document.getElementById('end-subtitle');
                        
                        overlay.classList.add('active');
                        
                        if (data.reason === "success") {
                            title.textContent = "¡Impacto Exitoso!";
                            title.className = "text-6xl font-black mb-4 tracking-tight text-emerald-400";
                            subtitle.textContent = `El agente alcanzó el objetivo en ${data.step} pasos.`;
                            logConsole("¡OBJETIVO ABATIDO CON ÉXITO! Bono de Impacto otorgado.", "success");
                        } else if (data.reason === "stuck") {
                            title.textContent = "Agente Estancado";
                            title.className = "text-6xl font-black mb-4 tracking-tight text-amber-400";
                            subtitle.textContent = `El agente frenó antes de la meta (distancia ${data.distance.toFixed(2)}).`;
                            logConsole(`Agente estancado en mínimo local a ${data.distance.toFixed(2)} de la diana.`, "warning");
                        } else {
                            title.textContent = "Límite de Tiempo Alcanzado";
                            title.className = "text-6xl font-black mb-4 tracking-tight text-rose-500";
                            subtitle.textContent = "El escorpión no logró llegar a la diana a tiempo.";
                            logConsole("Simulación terminada por truncamiento (tiempo agotado).", "warning");
                        }
                        ws.close();
                    }
                }
            };

            ws.onclose = () => {
                logConsole("Enlace de telemetría cerrado.", "warning");
            };
        }

        function resetSimulation() {
            if (ws) {
                ws.close();
            }
            setTimeout(() => {
                startSimulation();
            }, 100);
        }
    </script>
</body>
</html>
"""

# 3. Endpoints de FastAPI
@app.get("/")
async def serve_ui():
    """Sirve la interfaz web estática de Tailwind + Canvas."""
    return HTMLResponse(html_content)

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    """Enlace de telemetría bidireccional en tiempo real con registro en terminal."""
    await websocket.accept()
    print("\n" + "=" * 55, flush=True)
    print("> Conexión WebSocket establecida con el servidor de IA.", flush=True)
    print("> Iniciando episodio continuo...", flush=True)
    
    env = ScorpionEnv()
    obs, info = env.reset()
    
    step = 0
    stagnant_frames = 0
    last_distance = float(info.get("distance", getattr(env, "prev_distancia", 10.0)))
    
    try:
        while True:
            # Selección de acción directa de la política PPO entrenada
            if model is not None:
                action, _ = model.predict(obs, deterministic=True)
            else:
                action = env.action_space.sample()
            
            # Ejecutar el paso físico
            obs, reward, terminated, truncated, info = env.step(action)
            step += 1
            
            current_dist = float(info.get("distance", 0.0))
            
            # Control de estancamiento
            speed = abs(env.omega1) + abs(env.omega2)
            dist_change = abs(current_dist - last_distance)
            
            if speed < 0.03 and dist_change < 0.008:
                stagnant_frames += 1
            else:
                stagnant_frames = 0
            last_distance = current_dist
            
            t1, t2 = float(action[0]), float(action[1])
            
            # Límite de pasos o fin por estancamiento
            is_stuck = (stagnant_frames >= 70 and current_dist > 2.5)
            if is_stuck or step >= env.max_steps:
                truncated = True
            
            # Empaquetar estado para JSON
            payload = {
                "status": "running",
                "step": step,
                "theta1": float(env.theta1),
                "theta2": float(env.theta2),
                "torque1": t1,
                "torque2": t2,
                "x_codo": float(info.get("x_codo", 0.0)),
                "y_codo": float(info.get("y_codo", 0.0)),
                "x_tip": float(info.get("x_tip", 0.0)),
                "y_tip": float(info.get("y_tip", 0.0)),
                "target_x": float(env.target_x),
                "target_y": float(env.target_y),
                "distance": current_dist,
                "reward": float(reward)
            }
            
            # Imprimir en consola de la terminal cada 15 frames para sincronía exacta con la UI
            if step % 15 == 0 and not (terminated or truncated):
                print(f"> [Frame {step}] Ajustando torques. Recompensa actual: {reward:.2f}", flush=True)
            
            # Evaluar fin de episodio
            if terminated or truncated:
                payload["status"] = "ended"
                if terminated:
                    payload["reason"] = "success"
                    print("> ¡OBJETIVO ABATIDO CON ÉXITO! Bono de Impacto otorgado.", flush=True)
                elif is_stuck:
                    payload["reason"] = "stuck"
                    print(f"> [Aviso] Agente estancado en mínimo local a distancia {current_dist:.2f}. Finalizando episodio.", flush=True)
                else:
                    payload["reason"] = "timeout"
                    print(f"> Simulación terminada por truncamiento (máximo de pasos alcanzado en frame {step}).", flush=True)
                
                await websocket.send_text(json.dumps(payload))
                break
            
            # Transmitir frame
            await websocket.send_text(json.dumps(payload))
            await asyncio.sleep(0.05)
            
    except WebSocketDisconnect:
        print("> Cliente WebSocket desconectado.", flush=True)
    except Exception as e:
        print(f"> Error en sesión: {e}", flush=True)
    finally:
        print("> Enlace de telemetría cerrado.", flush=True)
        print("=" * 55 + "\n", flush=True)
        env.close()

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8001)
