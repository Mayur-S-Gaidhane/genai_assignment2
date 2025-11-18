#!/usr/bin/env bash
# Start three agent servers in background (use nohup so they survive session)
nohup python3 -m code.agents.reader_server > reader.log 2>&1 &
nohup python3 -m code.agents.summarizer_server > summarizer.log 2>&1 &
nohup python3 -m code.agents.critic_server > critic.log 2>&1 &
echo "Agents started (ports 5100,5200,5300). Check reader.log, summarizer.log, critic.log"
