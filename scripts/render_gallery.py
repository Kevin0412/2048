import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import random
import torch
from game2048 import game
from PIL import Image,ImageDraw,ImageFont
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

out=Path("render-output")
out.mkdir(exist_ok=True)
preview=Path("docs/generated")
preview.mkdir(parents=True,exist_ok=True)
torch.set_num_threads(1)
model=torch.jit.load("best_policy_net.pt",map_location="cpu").eval()
font=ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",25)
small=ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",17)
actions="wasd"
def frame(g,action):
    im=Image.new("RGB",(680,350),"#0d1117")
    d=ImageDraw.Draw(im)
    d.rectangle((0,0,680,37),fill="#21262d")
    d.text((15,9),"2048 / DQN terminal replay",font=small,fill="#e6edf3")
    s=f"$ python game2048.py\nscore: {g.score}  movements: {g.movements}\n{g.board}w:up a:left s:down d:right {action}"
    d.multiline_text((24,57),s,font=font,fill="#9be9a8",spacing=8)
    return im
def play(seed,record=False):
    random.seed(seed)
    g=game()
    g.new_bolck()
    g.new_bolck()
    frames=[]
    for step in range(4000):
        if g.board.end(): break
        with torch.inference_mode():
            q=model(torch.tensor(g.board.normalize_2d(),dtype=torch.float32).reshape(1,1,4,4)).flatten()
        legal=[i for i,a in enumerate(actions) if g.board.moveable(a)]
        if not legal: break
        i=int(q.argmax())
        if i not in legal: i=random.choice(legal)
        a=actions[i]
        if record and step%3==0: frames.append(frame(g,a))
        assert g.move2(a)
        g.new_bolck()
        g.end()
    if record: frames.append(frame(g,"game over" if g.board.end() else "step limit"))
    return g.score,g.board.max_tile(),frames
score,tile,frames=play(2021,True)
frames[-1].save(preview/"terminal.webp",quality=90)
frames[0].save(out/"terminal-replay.gif",save_all=True,append_images=frames[1:],duration=110,loop=0,optimize=True)
results=[play(s)[:2] for s in range(16)]
(out/"scores.csv").write_text("seed,score,max_tile\n"+"".join(f"{i},{s},{t}\n" for i,(s,t) in enumerate(results)))
fig,ax=plt.subplots(figsize=(7,4))
ax.hist([s for s,t in results],bins=8)
ax.set(xlabel="Score",ylabel="Games",title="DQN: 16 seeded games (CPU)")
fig.tight_layout()
fig.savefig(out/"score-distribution.png",dpi=130)
plt.close(fig)
print("Replay:",score,tile)
