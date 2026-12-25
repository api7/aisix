#!/usr/bin/env bash
# The servers the `rust unit + coverage` CI job runs its integration tests
# against, beyond its service containers. CI starts this in the background
# before the toolchain and cache setup and waits for it before the tests;
# every wait in here polls the condition the tests need instead of sleeping.
set -euo pipefail

retry="$(dirname "$0")/registry-retry.sh"
REDIS_IMAGE=redis:7-alpine

# Up to 30 s for "$@" to succeed.
wait_for() {
  local what=$1
  shift
  for _ in $(seq 60); do
    "$@" >/dev/null 2>&1 && return 0
    sleep 0.5
  done
  echo "::error::$what"
  return 1
}

# The authenticated etcds, on 2479 and 2579.
#
# Not service containers: a user has to be created and `auth enable` called
# after the server is up, which service containers cannot do.
#
# The second issues JWT tokens with a lifetime short enough for a test to sit
# out a real expiry. It is a cluster of its own so that neither that lifetime,
# nor the auth-store changes those tests make, can reach the first.
# Their image is the one the job's `etcd` service container runs, so it is
# already on the runner and needs no pull.
start_auth_etcds() {
  # Signing key for the JWT cluster below. Generated per run and thrown away
  # with the runner: it authenticates nothing outside this job.
  mkdir -p /tmp/etcd-jwt
  openssl genpkey -algorithm RSA -out /tmp/etcd-jwt/jwt.key -pkeyopt rsa_keygen_bits:2048
  openssl rsa -in /tmp/etcd-jwt/jwt.key -pubout -out /tmp/etcd-jwt/jwt.pub
  start_auth_etcd() {
    local name=$1 client=$2 peer=$3
    shift 3
    docker run -d --name "$name" -p "$client:$client" -v /tmp/etcd-jwt:/keys \
      ghcr.io/api7/etcd:v3.5.18 \
      /usr/local/bin/etcd --name "$name" "$@" \
      --listen-client-urls "http://0.0.0.0:$client" \
      --advertise-client-urls "http://127.0.0.1:$client" \
      --listen-peer-urls "http://0.0.0.0:$peer" \
      --initial-advertise-peer-urls "http://127.0.0.1:$peer" \
      --initial-cluster "$name=http://127.0.0.1:$peer"
    etcdctl() {
      docker exec -e ETCDCTL_API=3 -e ETCDCTL_ENDPOINTS="http://127.0.0.1:$client" \
        "$name" etcdctl "$@"
    }
    # Fail here rather than let the three `etcdctl` calls below fail one at
    # a time with a connection error that says nothing about which cluster
    # never came up.
    wait_for "$name never became ready on $client" etcdctl endpoint health
    etcdctl user add root:aisix-ci-etcd
    etcdctl user grant-role root root
    etcdctl auth enable
  }
  start_auth_etcd etcd-auth 2479 2480
  # Keep `ttl=` in step with ETCD_AUTH_TTL_TEST_SECS in ci.yml.
  start_auth_etcd etcd-auth-ttl 2579 2580 \
    --auth-token 'jwt,pub-key=/keys/jwt.pub,priv-key=/keys/jwt.key,sign-method=RS256,ttl=5s'
}

# `sentinel get-master-addr-by-name` prints host and port on separate lines;
# join them so the IP+port match isn't defeated by grep's per-line matching.
sentinel_resolves() {
  local container=$1 port=$2 master=$3 addr=$4
  grep -qE "$addr" <<<"$(docker exec "$container" redis-cli -p "$port" \
    sentinel get-master-addr-by-name "$master" | tr -d '\r' | tr '\n' ' ')"
}

# The `redis` service covers single-node. Here we bring up a 3-node cluster
# (7000-7002) and a sentinel (26379) monitoring the 6379 service as
# `mymaster`, so the cache + ratelimit integration tests exercise the
# cluster/sentinel connection modes. Host networking + announce-ip keep the
# advertised addresses reachable from the test process.
start_redis_topologies() {
  "$retry" docker pull "$REDIS_IMAGE"
  for p in 7000 7001 7002; do
    docker run -d --name "rediscl-$p" --network host "$REDIS_IMAGE" \
      redis-server --port "$p" --cluster-enabled yes --cluster-config-file nodes.conf \
      --cluster-node-timeout 5000 --cluster-announce-ip 127.0.0.1 --appendonly no
  done
  for p in 7000 7001 7002; do
    wait_for "Redis cluster node $p did not come up" \
      bash -c "docker exec rediscl-$p redis-cli -p $p ping | grep -q PONG"
  done
  docker exec rediscl-7000 redis-cli --cluster create \
    127.0.0.1:7000 127.0.0.1:7001 127.0.0.1:7002 --cluster-replicas 0 --cluster-yes
  # Fail fast if the cluster never formed, instead of letting the
  # integration tests surface it later as confusing connection errors.
  wait_for "Redis cluster did not become ready" \
    bash -c "docker exec rediscl-7000 redis-cli -p 7000 cluster info | grep -q 'cluster_state:ok'"

  printf 'port 26379\nsentinel monitor mymaster 127.0.0.1 6379 1\nsentinel down-after-milliseconds mymaster 5000\nsentinel failover-timeout mymaster 10000\n' > /tmp/sentinel.conf
  docker run -d --name redis-sentinel --network host -v /tmp/sentinel.conf:/data/sentinel.conf \
    "$REDIS_IMAGE" redis-sentinel /data/sentinel.conf
  wait_for "Sentinel 26379 did not resolve mymaster" \
    sentinel_resolves redis-sentinel 26379 mymaster '127\.0\.0\.1 +6379'

  # Failover topology: master (6381) + replica (6382) + sentinel (26380)
  # monitoring `myfo`, so the failover/reconnect test can force a real
  # promotion. The sentinel conf dir is mounted (not a single file) so
  # sentinel can rewrite it on failover.
  docker run -d --name redis-fo-master --network host "$REDIS_IMAGE" redis-server --port 6381
  docker run -d --name redis-fo-replica --network host "$REDIS_IMAGE" \
    redis-server --port 6382 --replicaof 127.0.0.1 6381 --replica-announce-ip 127.0.0.1
  wait_for "Failover replica 6382 did not sync from master 6381" \
    bash -c "docker exec redis-fo-replica redis-cli -p 6382 info replication | grep -q 'master_link_status:up'"
  mkdir -p /tmp/sentinel-fo
  printf 'port 26380\nsentinel monitor myfo 127.0.0.1 6381 1\nsentinel down-after-milliseconds myfo 5000\nsentinel failover-timeout myfo 10000\nsentinel parallel-syncs myfo 1\n' > /tmp/sentinel-fo/sentinel.conf
  docker run -d --name redis-fo-sentinel --network host -v /tmp/sentinel-fo:/data \
    "$REDIS_IMAGE" redis-sentinel /data/sentinel.conf
  wait_for "Failover sentinel 26380 did not resolve myfo to the master" \
    sentinel_resolves redis-fo-sentinel 26380 myfo '127\.0\.0\.1 +6381'

  # A password-protected Redis for the credential-refusal tests. Its own
  # server because `requirepass` is server-wide.
  docker run -d --name redis-auth --network host "$REDIS_IMAGE" \
    redis-server --port 6390 --requirepass aisix-ci-redis
  wait_for "Authenticated Redis 6390 did not come up" \
    bash -c "docker exec redis-auth redis-cli -p 6390 -a aisix-ci-redis ping 2>/dev/null | grep -q PONG"
}

# Independent of each other, so started side by side.
start_auth_etcds > /tmp/rust-unit-etcd.log 2>&1 &
etcd=$!
start_redis_topologies > /tmp/rust-unit-redis.log 2>&1 &
redis_pid=$!
status=0
wait "$etcd" || status=1
wait "$redis_pid" || status=1
echo "::group::authenticated etcds"; cat /tmp/rust-unit-etcd.log; echo "::endgroup::"
echo "::group::Redis cluster + sentinel"; cat /tmp/rust-unit-redis.log; echo "::endgroup::"
exit "$status"
