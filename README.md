# ACCESS.AI — AI-Powered Emergency Assistance (Demo Prototype)

This repo contains a **demo-ready prototype** for an AI-powered emergency assistance solution designed for people with disabilities (hackathon prototype, not a production safety system).

## Run the demo

Requirements: Python 3 (no external dependencies).

```bash
python3 prototype/emergency_assist.py --scenario fall
python3 prototype/emergency_assist.py --scenario voice
python3 prototype/emergency_assist.py --scenario inactivity
```

### Check-in modes (accessibility simulation)

- **Tap mode** (default): type `o` for OK or `h` for HELP.
- **Voice mode**: type `s` to simulate “I need help”.
- **Auto mode**: no user response available; the system will escalate gently after waiting.

Examples:

```bash
python3 prototype/emergency_assist.py --scenario fall --mode tap
python3 prototype/emergency_assist.py --scenario voice --mode voice
python3 prototype/emergency_assist.py --scenario inactivity --mode auto
```

## What it outputs

- **Detection**: kind (fall/voice/inactivity), confidence, severity score, short explanation.
- **Check-in**: cancels if the user confirms they are OK.
- **Notification (simulated)**: prints a structured message and writes events to `prototype/outbox/events.jsonl`.
