#!/bin/bash
# Two network namespaces on an isolated bridge (no uplink):
#   srv  10.0.1.10  runs real nginx, OpenSSH and dnsmasq (the monitored server, "web01")
#   net  10.0.9.2   the outside world; extra source IPs are added as aliases so log lines carry real client IPs
# usage: sudo netns.sh up|down|addip <ip>
set -e
case "$1" in
up)
  ip link add br-ng type bridge 2>/dev/null || true; ip link set br-ng up
  for n in srv net; do
    ip netns add $n 2>/dev/null || true
    ip link add v-$n type veth peer name eth0 netns $n 2>/dev/null || true
    ip link set v-$n master br-ng up; ip -n $n link set eth0 up; ip -n $n link set lo up
  done
  ip -n srv addr add 10.0.1.10/8 dev eth0 2>/dev/null || true
  ip -n net addr add 10.0.9.2/8 dev eth0 2>/dev/null || true
  # the outside namespace routes every other address through srv's subnet (all on-link in 0.0.0.0/0)
  ip -n net route add default dev eth0 2>/dev/null || true
  ip -n srv route add default dev eth0 2>/dev/null || true
  echo up ;;
down)
  ip netns del srv 2>/dev/null || true; ip netns del net 2>/dev/null || true; ip link del br-ng 2>/dev/null || true ;;
addip)
  ip -n net addr add $2/32 dev eth0 2>/dev/null || true ;;
*) echo "usage: $0 up|down|addip <ip>"; exit 1 ;;
esac
