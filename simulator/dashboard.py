"""Local browser dashboard for watching headless-agent training."""

from __future__ import annotations

import json
import threading
import time
from urllib.error import URLError
from urllib.request import urlopen
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from simulator.agent import QLearningAgent
from simulator.catalog import find_rod, load_rods
from simulator.environment import FishingEnvironment

MODEL_PATH = Path("models/fishing_agent.json")

PAGE = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>FischAI Â· Training Lab</title><style>
:root{color-scheme:light;--bg:#f3f8f3;--panel:#ffffff;--line:#dce8dc;--muted:#718173;--cyan:#16855a;--blue:#49aa71;--gold:#d58b24;--pink:#d54f70}
*{box-sizing:border-box}body{margin:0;background:radial-gradient(ellipse at 20% -10%,#dcefe2 0,transparent 48%),var(--bg);color:#18271d;font:15px/1.5 Inter,ui-sans-serif,system-ui,Segoe UI,sans-serif}
.wrap{max-width:1180px;margin:auto;padding:34px 22px 60px}.top{display:flex;justify-content:space-between;align-items:center;gap:20px;margin-bottom:26px}.brand{display:flex;align-items:center;gap:14px}.mark{width:44px;height:44px;border-radius:14px;background:linear-gradient(145deg,#63d69c,#218858);display:grid;place-items:center;color:#fff;font-size:22px;font-weight:900;box-shadow:0 8px 28px #25985a35}.eyebrow{color:var(--cyan);font-size:11px;font-weight:800;letter-spacing:.18em;text-transform:uppercase}h1{font-size:25px;letter-spacing:-.04em;margin:2px 0}.status{display:flex;align-items:center;gap:9px;border:1px solid var(--line);background:#ffffffc9;padding:9px 13px;border-radius:999px;color:var(--muted);font-size:12px}.dot{width:8px;height:8px;border-radius:50%;background:#a4afa4}.dot.live{background:#22a861;box-shadow:0 0 12px #35b87570}
.layout{display:grid;grid-template-columns:340px 1fr;gap:18px}.card{background:linear-gradient(160deg,#fff,#fbfdfb);border:1px solid var(--line);border-radius:18px;padding:20px;box-shadow:0 12px 35px #183c2010}.card h2{font-size:14px;margin:0 0 16px;letter-spacing:.01em}.form{display:grid;gap:14px}.field label{display:block;color:var(--muted);font-size:11px;font-weight:700;letter-spacing:.08em;text-transform:uppercase;margin-bottom:6px}select,input{width:100%;border:1px solid #d7e3d7;background:#fbfdfb;color:#223328;padding:11px 12px;border-radius:10px;font:inherit;outline:none}select:focus,input:focus{border-color:var(--cyan);box-shadow:0 0 0 3px #16855a18}.row{display:grid;grid-template-columns:1fr 1fr;gap:10px}.buttons{display:flex;gap:9px;margin-top:2px}button{border:0;border-radius:10px;padding:11px 15px;font-weight:800;font-size:13px;cursor:pointer;transition:.15s}button:hover{transform:translateY(-1px);filter:brightness(1.04)}button:disabled{opacity:.45;cursor:not-allowed;transform:none}.primary{background:linear-gradient(110deg,#36b879,#197b4d);color:#fff;flex:1}.stop{background:#fff0f1;color:#b9324d;border:1px solid #f0c8ce}.hint{font-size:11px;color:#718173;margin:13px 0 0}.main{display:grid;gap:18px}.metrics{display:grid;grid-template-columns:repeat(4,1fr);gap:11px}.metric{padding:15px 16px;border-radius:14px;background:#f6faf6;border:1px solid #e5eee5}.metric .k{font-size:10px;color:var(--muted);letter-spacing:.1em;text-transform:uppercase}.metric .v{font-size:24px;font-weight:800;letter-spacing:-.04em;margin-top:4px;color:#243b2a}.metric .sub{color:#829084;font-size:10px;margin-top:2px}.chartbox{height:215px;position:relative}.chartbox canvas{width:100%;height:100%}.legend{display:flex;gap:16px;color:var(--muted);font-size:10px;margin-top:8px}.legend i{width:8px;height:8px;display:inline-block;border-radius:3px;margin-right:6px}.lower{display:grid;grid-template-columns:1.2fr .8fr;gap:18px}.progress-wrap{height:10px;border-radius:99px;background:#e4ece4;overflow:hidden;margin:12px 0 8px}.progress{height:100%;width:0;background:linear-gradient(90deg,#32bc78,#197d4d);transition:width .3s}.progress-caption{display:flex;justify-content:space-between;font-size:11px;color:var(--muted)}.detail{border-top:1px solid var(--line);padding-top:13px;margin-top:13px;display:grid;grid-template-columns:1fr 1fr;gap:11px}.detail span{display:block;color:var(--muted);font-size:10px;text-transform:uppercase;letter-spacing:.07em}.detail b{font-size:12px;display:block;margin-top:3px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}.feed{height:102px;overflow:auto;color:#536557;font:11px/1.8 ui-monospace,Consolas,monospace}.feed div{border-bottom:1px solid #eef3ee}.feed time{color:#849486;margin-right:8px}.note{color:#718173;font-size:11px;margin:0}.toast{position:fixed;bottom:20px;right:20px;background:#fff;border:1px solid #cfe0d0;border-radius:12px;padding:11px 15px;color:#263b2a;box-shadow:0 10px 30px #20302020;opacity:0;transform:translateY(8px);transition:.2s;pointer-events:none}.toast.show{opacity:1;transform:translateY(0)}
@media(max-width:850px){.layout{grid-template-columns:1fr}.metrics{grid-template-columns:repeat(2,1fr)}.lower{grid-template-columns:1fr}.top{align-items:flex-start}.status{margin-top:4px}}@media(max-width:500px){.wrap{padding:22px 14px}.top{display:block}.status{display:inline-flex;margin-top:14px}.metrics{gap:7px}.metric{padding:12px}.metric .v{font-size:21px}}
</style></head><body><div class="wrap">
<header class="top"><div class="brand"><div class="mark">â‰‹</div><div><div class="eyebrow">FischAI / local simulator</div><h1>Training Lab</h1></div></div><div class="status"><span class="dot" id="dot"></span><span id="status">Idle Â· ready to train</span></div></header>
<div class="layout"><aside class="card"><h2>Training setup</h2><div class="form">
<div class="field"><label for="rod">Rod curriculum</label><select id="rod"><option value="*">Mixed catalog Â· all rods</option></select></div>
<div class="row"><div class="field"><label for="episodes">Episodes per rod</label><input id="episodes" type="number" min="1" max="1000000" value="10000"></div><div class="field"><label for="seed">Random seed</label><input id="seed" type="number" value="7"></div></div>
<div class="row"><div class="field"><label for="alpha">Learning rate</label><input id="alpha" type="number" min="0.01" max="1" step="0.01" value="0.15"></div><div class="field"><label for="gamma">Future reward</label><input id="gamma" type="number" min="0" max="1" step="0.01" value="0.95"></div></div>
<div class="buttons"><button class="primary" id="start">â–¶ &nbsp;Train selected</button><button class="primary" id="full">âŸ³ &nbsp;Full train</button></div><div class="buttons"><button class="stop" id="stop" disabled>Stop</button></div></div><p class="hint">Full train visits every catalog rod in order, for the episode count shown per rod. One policy keeps learning across rod changes. Progress updates live.</p>
<div class="detail"><div><span>Policy file</span><b>models/fishing_agent.json</b></div><div><span>Algorithm</span><b>Q-learning Â· discrete</b></div><div><span>Action set</span><b>âˆ’1 Â· âˆ’0.5 Â· 0 Â· 0.5 Â· 1</b></div><div><span>Trainer</span><b>Headless environment</b></div></div></aside>
<main class="main"><section class="card"><div class="metrics"><div class="metric"><div class="k">Episode</div><div class="v" id="episode">0</div><div class="sub" id="episodeSub">of 0</div></div><div class="metric"><div class="k">Catch rate</div><div class="v" id="rate">â€”</div><div class="sub">rolling 100 episodes</div></div><div class="metric"><div class="k">Mean reward</div><div class="v" id="reward">â€”</div><div class="sub">rolling 100 episodes</div></div><div class="metric"><div class="k">Known states</div><div class="v" id="states">0</div><div class="sub">visited by the learner</div></div></div>
<div class="progress-wrap"><div class="progress" id="progress"></div></div><div class="progress-caption"><span id="progressText">No training run</span><span id="percent">0%</span></div></section>
<section class="card"><h2>Learning curve <span style="color:var(--muted);font-weight:400">Â· latest 300 episodes</span></h2><div class="chartbox"><canvas id="chart"></canvas></div><div class="legend"><span><i style="background:var(--cyan)"></i>Reward</span><span><i style="background:var(--gold)"></i>Catch success Â· 100 ep rolling</span></div></section>
<div class="lower"><section class="card"><h2>Current episode</h2><div class="progress-wrap"><div class="progress" id="catchProgress"></div></div><div class="progress-caption"><span id="catchText">Waiting for the next episode</span><span id="steps">â€”</span></div><div class="detail"><div><span>Current rod</span><b id="currentRod">â€”</b></div><div><span>Exploration</span><b id="epsilon">â€”</b></div><div><span>Last result</span><b id="lastResult">â€”</b></div><div><span>Wall time</span><b id="elapsed">00:00</b></div></div></section>
<section class="card"><h2>Training log</h2><div class="feed" id="feed"><div><time>ready</time>Dashboard connected to local simulator.</div></div><p class="note">Runs locally at 127.0.0.1. The game itself is not accessed.</p></section></div></main></div></div><div class="toast" id="toast"></div>
<script>
const $=id=>document.getElementById(id), canvas=$('chart'),ctx=canvas.getContext('2d');let points=[],lastLog=0,seenDone=false;
function toast(s){$('toast').textContent=s;$('toast').classList.add('show');setTimeout(()=>$('toast').classList.remove('show'),2600)}
function log(s){const row=document.createElement('div');row.innerHTML=`<time>${new Date().toLocaleTimeString()}</time>${s}`;$('feed').prepend(row);while($('feed').children.length>40)$('feed').lastChild.remove()}
function draw(){const box=canvas.getBoundingClientRect(),dpr=window.devicePixelRatio||1;if(canvas.width!==Math.round(box.width*dpr)||canvas.height!==Math.round(box.height*dpr)){canvas.width=Math.round(box.width*dpr);canvas.height=Math.round(box.height*dpr)}const w=box.width,h=box.height;ctx.setTransform(dpr,0,0,dpr,0,0);ctx.clearRect(0,0,w,h);const pad={l:34,r:8,t:12,b:22},cw=w-pad.l-pad.r,ch=h-pad.t-pad.b;ctx.font='10px system-ui';ctx.strokeStyle='#263650';ctx.fillStyle='#8092ad';ctx.lineWidth=1;for(let i=0;i<=4;i++){const y=pad.t+ch*i/4;ctx.beginPath();ctx.moveTo(pad.l,y);ctx.lineTo(w-pad.r,y);ctx.stroke();ctx.fillText((1-i*.5).toFixed(1),3,y+3)}if(points.length<2)return;function line(key,color,min,max){ctx.beginPath();ctx.strokeStyle=color;ctx.lineWidth=2;points.forEach((p,i)=>{const x=pad.l+cw*i/(points.length-1),v=Math.max(min,Math.min(max,p[key]));const y=pad.t+ch*(1-(v-min)/(max-min));i?ctx.lineTo(x,y):ctx.moveTo(x,y)});ctx.stroke()}line('reward','#59e1d2',-1,1);line('rate','#ffc76b',0,1)}
async function api(path,opts){const r=await fetch(path,opts);const j=await r.json();if(!r.ok)throw Error(j.error||'Request failed');return j}
async function refresh(){try{const s=await api('/api/status');$('dot').classList.toggle('live',s.running);$('status').textContent=s.running?`Training Â· resumed at ${s.previous_episodes.toLocaleString()} episodes`:s.error?'Stopped Â· error':'Idle Â· ready to train';$('start').disabled=s.running;$('full').disabled=s.running;$('stop').disabled=!s.running||s.external_run;$('episode').textContent=s.episode.toLocaleString();$('episodeSub').textContent=`of ${s.total.toLocaleString()}`;$('rate').textContent=s.rate===null?'â€”':`${(s.rate*100).toFixed(1)}%`;$('reward').textContent=s.reward===null?'â€”':s.reward.toFixed(3);$('states').textContent=s.states.toLocaleString();$('progress').style.width=`${s.total?100*s.episode/s.total:0}%`;$('percent').textContent=s.total?`${(100*s.episode/s.total).toFixed(1)}%`:'0%';$('progressText').textContent=s.running?`${s.mode==='full'?`Rod ${s.rod_index}/${s.rod_count} Â· `:''}Training in progress`:s.episode?`Finished ${s.episode.toLocaleString()} episodes`:'No training run';$('currentRod').textContent=s.rod||'â€”';$('epsilon').textContent=s.epsilon===null?'â€”':s.epsilon.toFixed(3);$('lastResult').textContent=s.last_result||'â€”';$('catchProgress').style.width=`${(s.catch_progress||0)*100}%`;$('catchText').textContent=s.running?`Catch progress ${(s.catch_progress*100).toFixed(0)}%`:'Waiting for the next episode';$('steps').textContent=s.steps?`${s.steps} steps`:'';$('elapsed').textContent=s.elapsed||'00:00';if(s.history.length!==points.length||s.history.at(-1)?.episode!==points.at(-1)?.episode){points=s.history;draw()}if(s.log_count>lastLog){for(const line of s.logs.slice(0,s.log_count-lastLog).reverse())log(line);lastLog=s.log_count}if(s.error&&!seenDone){toast(s.error);seenDone=true}else if(!s.running&&s.episode&& !seenDone){log(`Saved policy after ${s.episode} episodes.`);seenDone=true}}catch(e){$('status').textContent='Server connection lost'}}
async function init(){const d=await api('/api/rods');for(const r of d.rods){const o=document.createElement('option');o.value=r.name;o.textContent=r.name;$('rod').append(o)}await refresh();setInterval(refresh,500)}
$('start').onclick=async()=>{try{seenDone=false;lastLog=0;points=[];await api('/api/start',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({rod:$('rod').value,episodes:+$('episodes').value,seed:+$('seed').value,alpha:+$('alpha').value,gamma:+$('gamma').value})});log('Training started.')}catch(e){toast(e.message)}};
$('full').onclick=async()=>{try{seenDone=false;lastLog=0;points=[];await api('/api/start',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({rod:'*',mode:'full',episodes:+$('episodes').value,seed:+$('seed').value,alpha:+$('alpha').value,gamma:+$('gamma').value})});log('Full training started: every rod, in catalog order.')}catch(e){toast(e.message)}};
$('stop').onclick=async()=>{try{await api('/api/stop',{method:'POST'});log('Stop requested; current episode will finish first.')}catch(e){toast(e.message)}};window.addEventListener('resize',draw);init().catch(e=>toast(e.message));
</script></body></html>'''


class TrainingRun:
    def __init__(self):
        self.lock = threading.Lock()
        self.worker: threading.Thread | None = None
        self.stop_event = threading.Event()
        self.running = False
        self.episode = self.total = self.states = 0
        self.rod = ""
        self.mode = "single"
        self.rod_index = self.rod_count = 0
        self.previous_episodes = 0
        self.epsilon: float | None = None
        self.last_result = ""
        self.catch_progress = 0.0
        self.steps = 0
        self.started = 0.0
        self.error = ""
        self.log_lines: deque[str] = deque(maxlen=100)
        self.history: deque[dict[str, float | int]] = deque(maxlen=300)
        self.last_reward: float | None = None
        self.last_rate: float | None = None

    def start(self, config: dict[str, Any]) -> None:
        with self.lock:
            if self.running:
                raise ValueError("Training is already running")
            self.stop_event.clear()
            self.running = True
            self.episode = 0
            self.total = config["episodes"]
            self.mode = config.get("mode", "single")
            self.rod_count = len(load_rods()) if self.mode == "full" else 1
            if self.mode == "full":
                self.total *= self.rod_count
            self.rod_index = 0
            self.states = 0
            self.rod = "Startingâ€¦"
            self.epsilon = None
            self.last_result = ""
            self.catch_progress = 0.0
            self.steps = 0
            self.started = time.monotonic()
            self.error = ""
            self.log_lines.clear()
            self.history.clear()
            self.last_reward = self.last_rate = None
            self.previous_episodes = 0
            self.worker = threading.Thread(target=self._train, args=(config,), daemon=True)
            self.worker.start()

    def stop(self) -> None:
        self.stop_event.set()

    def _train(self, c: dict[str, Any]) -> None:
        try:
            if MODEL_PATH.exists():
                agent, previous_metadata = QLearningAgent.load(MODEL_PATH, seed=c["seed"])
                previous_episodes = int(previous_metadata.get("episodes", 0))
            else:
                agent, previous_metadata, previous_episodes = QLearningAgent(seed=c["seed"]), {}, 0
            with self.lock:
                self.previous_episodes = previous_episodes
                self.log_lines.append(f"Resumed saved policy at {previous_episodes:,} episodes with {len(agent.q):,} learned states." if previous_episodes else f"Started a new policy with {len(agent.q):,} learned states.")
            rods = load_rods()
            full_rods = c.get("mode") == "full"
            selected_rods = rods if full_rods else [find_rod(c["rod"])] if c["rod"] != "*" else []
            fixed_rod = selected_rods[0] if len(selected_rods) == 1 and not full_rods else None
            rng = __import__("random").Random(c["seed"])
            passive_sessions: dict[str, dict[str, Any]] = {}
            rod_agents: dict[str, QLearningAgent] = {}
            rewards: deque[float] = deque(maxlen=100)
            successes: deque[int] = deque(maxlen=100)
            curriculum = selected_rods or [None]
            total_episodes = c["episodes"] * len(curriculum)
            completed = 0
            for rod_index, selected_rod in enumerate(curriculum, start=1):
                if self.stop_event.is_set():
                    break
                with self.lock:
                    self.rod_index = rod_index
                    if full_rods:
                        self.log_lines.append(f"Starting rod {rod_index}/{len(curriculum)}: {selected_rod.name}.")
                for _ in range(c["episodes"]):
                    if self.stop_event.is_set():
                        break
                    episode = completed + 1
                    rod = selected_rod or rng.choice(rods)
                    epsilon = max(0.03, 1.0 - (previous_episodes + episode) / max(1, previous_episodes + total_episodes) * 0.97)
                    if full_rods:
                        rod_agents[rod.name] = agent
                        agent = QLearningAgent(seed=c["seed"] + episode)
                        prior_rod_policy = Path("models") / "rod_policies" / f"{rod.name}.json"
                        if prior_rod_policy.exists():
                            agent, _ = QLearningAgent.load(prior_rod_policy, seed=c["seed"] + episode)
                    env = FishingEnvironment(rod=rod, seed=c["seed"] + episode,
                                             passive_session=passive_sessions.setdefault(rod.name, {}))
                    obs = env.reset()
                    total_reward = 0.0
                    with self.lock:
                        self.rod = rod.name
                        self.epsilon = epsilon
                    while not obs["done"]:
                        state = agent.state(obs)
                        action_index = agent.act(obs, epsilon)
                        next_obs, reward, done = env.step(agent.ACTIONS[action_index])
                        next_state = agent.state(next_obs)
                        future = 0.0 if done else max(agent.q[next_state])
                        old = agent.q[state][action_index]
                        agent.q[state][action_index] = old + c["alpha"] * (reward + c["gamma"] * future - old)
                        obs = next_obs
                        total_reward += reward
                        with self.lock:
                            self.catch_progress = env.catch_progress
                            self.steps = env.total_steps
                    completed += 1
                    rewards.append(total_reward)
                    successes.append(int(env.catch_completed))
                    avg_reward = sum(rewards) / len(rewards)
                    rate = sum(successes) / len(successes)
                    with self.lock:
                        self.episode = completed
                        self.states = len(agent.q)
                        result_detail = ", ".join(env.catch_mutations) or (env.passive_events[-1] if env.passive_events else "")
                        self.last_result = (f"caught ${env.catch_value:.1f} {env.catch_rarity}" + (f" / {result_detail}" if result_detail else "")) if env.catch_completed else "timed out"
                        self.passive_event = env.passive_events[-1] if env.passive_events else (", ".join(env.catch_mutations) or "none")
                        self.history.append({"episode": completed, "reward": avg_reward, "rate": rate})
                        self.last_reward = avg_reward
                        self.last_rate = rate
                        if completed == 1 or completed % 100 == 0 or completed == total_episodes:
                            self.log_lines.append(f"Episode {completed:,}: {self.last_result}; rolling catch {rate:.0%}, reward {avg_reward:.3f}.")
                        if completed % 250 == 0:
                            agent.save(MODEL_PATH, {"episodes": previous_episodes + completed, "last_run_episodes": completed, "training_runs": int(previous_metadata.get("training_runs", 0)) + 1, "seed": c["seed"], "rod": "full catalog" if full_rods else "mixed" if fixed_rod is None else fixed_rod.name, "environment": "toy catch-bar simulator"})
                            if full_rods:
                                agent.save(Path("models") / "rod_policies" / f"{rod.name}.json", {"episodes": completed, "rod": rod.name, "environment": "toy catch-bar simulator"})
                if full_rods:
                    agent.save(Path("models") / "rod_policies" / f"{selected_rod.name}.json", {"episodes": completed, "rod": selected_rod.name, "environment": "toy catch-bar simulator"})
                    agent = rod_agents.pop(selected_rod.name)
                if full_rods and not self.stop_event.is_set():
                    with self.lock:
                        self.log_lines.append(f"Finished rod {rod_index}/{len(curriculum)}: {selected_rod.name}.")
            agent.save(MODEL_PATH, {"episodes": previous_episodes + completed, "last_run_episodes": completed, "training_runs": int(previous_metadata.get("training_runs", 0)) + 1, "seed": c["seed"], "rod": "full catalog" if full_rods else "mixed" if fixed_rod is None else fixed_rod.name, "environment": "toy catch-bar simulator"})
        except Exception as exc:  # surfaced in the dashboard status panel
            with self.lock:
                self.error = str(exc)
                self.log_lines.append(f"ERROR: {exc}")
        finally:
            with self.lock:
                self.running = False

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            elapsed = max(0, int(time.monotonic() - self.started)) if self.started else 0
            return {"running": self.running, "episode": self.episode, "total": self.total,
                    "states": self.states, "rod": self.rod, "epsilon": self.epsilon,
                    "mode": self.mode, "rod_index": self.rod_index, "rod_count": self.rod_count,
                    "previous_episodes": self.previous_episodes,
                    "last_result": self.last_result, "passive_event": getattr(self, "passive_event", ""),
                    "catch_progress": self.catch_progress,
                    "steps": self.steps, "elapsed": f"{elapsed//60:02d}:{elapsed%60:02d}",
                    "error": self.error, "history": list(self.history), "rate": self.last_rate,
                    "reward": self.last_reward, "logs": list(self.log_lines), "log_count": len(self.log_lines)}


RUN = TrainingRun()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args: Any) -> None:
        return  # keep the local console quiet

    def _json(self, value: Any, status: int = 200) -> None:
        body = json.dumps(value).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path == "/":
            body = PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif path == "/api/status":
            snapshot = RUN.snapshot()
            if not snapshot["running"]:
                external = another_run_status(self.server.server_port)
                if external and external.get("running"):
                    snapshot = external
                    snapshot["external_run"] = True
            self._json(snapshot)
        elif path == "/api/rods":
            self._json({"rods": [{"name": rod.name} for rod in load_rods()]})
        else:
            self._json({"error": "not found"}, 404)

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        try:
            if path == "/api/stop":
                RUN.stop()
                self._json({"ok": True})
                return
            if path != "/api/start":
                self._json({"error": "not found"}, 404)
                return
            size = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(min(size, 10000)))
            config = {"rod": str(payload.get("rod", "*")), "mode": str(payload.get("mode", "single")), "episodes": int(payload.get("episodes", 10000)),
                      "seed": int(payload.get("seed", 7)), "alpha": float(payload.get("alpha", 0.15)),
                      "gamma": float(payload.get("gamma", 0.95))}
            if not 1 <= config["episodes"] <= 1_000_000:
                raise ValueError("Episodes must be from 1 to 1,000,000")
            if config["mode"] not in {"single", "full"}:
                raise ValueError("Unknown training mode")
            if not 0 < config["alpha"] <= 1 or not 0 <= config["gamma"] <= 1:
                raise ValueError("Learning rate must be in (0, 1], future reward in [0, 1]")
            if config["rod"] != "*":
                find_rod(config["rod"])
            # A previous dashboard process can still be training from older
            # code and writing the shared model file. Refuse overlapping runs.
            if another_run_status(self.server.server_port):
                other = another_run_status(self.server.server_port) or {}
                if other.get("running"):
                    raise ValueError("Training is active in another dashboard process. Wait for it to finish before starting another run.")
            RUN.start(config)
            self._json({"ok": True})
        except (ValueError, KeyError, json.JSONDecodeError) as exc:
            self._json({"error": str(exc)}, 400)


def another_run_status(current_port: int) -> dict[str, Any] | None:
    for port in (8765, 8766, 8767, 8768, 8769):
        if port == current_port:
            continue
        try:
            with urlopen(f"http://127.0.0.1:{port}/api/status", timeout=0.25) as response:
                status = json.loads(response.read())
                if status.get("running"):
                    return status
        except (URLError, TimeoutError, OSError, json.JSONDecodeError):
            continue
    return None


def serve(host: str = "127.0.0.1", port: int = 8765) -> None:
    server = ThreadingHTTPServer((host, port), Handler)
    print(f"Training dashboard: http://{host}:{port}")
    print("Press Ctrl+C to stop the dashboard server.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nDashboard stopped.")
    finally:
        RUN.stop()
        server.server_close()

