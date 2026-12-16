#!/bin/sh
set -eu

cd "$(dirname "$0")"
exec ../eucalypt/target/release/eu config.eu -t main
