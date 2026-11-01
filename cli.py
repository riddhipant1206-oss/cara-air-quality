"""Terminal chat:  python cli.py   (set CARA_LLM_* env vars to use an LLM; otherwise runs offline with templates)."""
from cara.graph import Cara
from cara.memory import Session

if __name__ == "__main__":
    bot, sess = Cara(), Session(user_id="demo")
    print("CARA - campus air quality assistant (type 'quit' to exit)")
    while True:
        q = input("\nYou: ").strip()
        if q.lower() in ("quit", "exit"):
            break
        r = bot.ask(q, sess)
        print("CARA:", r["text"])
        if r["options"]:
            print("      options:", " | ".join(r["options"]))
