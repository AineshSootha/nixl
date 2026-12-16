/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

// LIBFABRIC failure bounds, on the mocked loopback fabric (see libfabric_mock_loopback.h):
//  - releaseReqH refuses (NIXL_IN_PROG) while a posted write of the handle has not completed, and
//    frees the handle once it has;
//  - a postXfer that fails part way leaves the handle expecting exactly the writes that were
//    accepted, so it completes and can be released (inline and thread-pool posting);
//  - send_eagain_timeout_ms bounds a control send the provider keeps refusing with FI_EAGAIN, and
//    does not fail a send that succeeds within the bound; 0 keeps retrying;
//  - handshake_timeout_s bounds the wait for a peer's handshake, and the environment variable
//    overrides the backend parameter;
//  - 0 and values the deadline arithmetic cannot hold fall back to the defaults.

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "../../utils/libfabric/libfabric_mock_loopback.h"
#include "libfabric_backend.h"
#include "test_utils.h"

using namespace std;
using namespace std::chrono;

static const size_t kFakeRails = 2;
static const string kAgent("BoundsAgent");
static const seconds kDeadline(10);

extern "C" int
__wrap_numa_max_node() {
    return 1;
}

extern "C" int
__wrap_numa_num_configured_nodes() {
    return 2;
}

extern "C" int
__wrap_fi_getinfo(uint32_t /*version*/,
                  const char * /*node*/,
                  const char * /*service*/,
                  uint64_t /*flags*/,
                  const struct fi_info * /*hints*/,
                  struct fi_info **info) {
    *info = mock_fi_info_chain(kFakeRails, 100ull * NIXL_LIBFABRIC_GIGA);
    for (fi_info *fi = *info; fi; fi = fi->next) {
        fi->domain_attr->mr_mode = FI_MR_VIRT_ADDR | FI_MR_PROV_KEY;
    }
    return 0;
}

extern "C" int
__wrap_fi_fabric(struct fi_fabric_attr * /*attr*/, struct fid_fabric **fabric, void * /*context*/) {
    *fabric = mock_fabric_create();
    return 0;
}

namespace {

int failures = 0;

void
check(bool cond, const string &what) {
    cout << (cond ? "PASS " : "FAIL ") << what << endl;
    if (!cond) {
        ++failures;
    }
}

unique_ptr<nixlLibfabricEngine>
makeEngine(const string &name, nixl_b_params_t &params, bool progress_thread) {
    nixlBackendInitParams init;
    init.localAgent = name;
    init.type = "LIBFABRIC";
    init.customParams = &params;
    init.enableProgTh = progress_thread;
    init.pthrDelay = 10;
    auto engine = make_unique<nixlLibfabricEngine>(&init);
    nixl_exit_on_failure(!engine->getInitErr(), "Failed to initialize engine", name);
    return engine;
}

// One engine writing to itself: src and dst are halves of one registration.
class SelfWrite {
public:
    SelfWrite(nixl_b_params_t &params, bool progress_thread, size_t descs, size_t desc_size)
        : descs_(descs),
          desc_size_(desc_size),
          engine_(makeEngine(kAgent, params, progress_thread)) {
        buf_.assign(2 * descs * desc_size, 0);
        nixlBlobDesc reg;
        reg.addr = reinterpret_cast<uintptr_t>(buf_.data());
        reg.len = buf_.size();
        reg.devId = 0;
        nixl_exit_on_failure(
            engine_->registerMem(reg, DRAM_SEG, local_md_), "registerMem failed", kAgent);
        nixl_exit_on_failure(
            engine_->loadLocalMD(local_md_, remote_md_), "loadLocalMD failed", kAgent);
        for (size_t k = 0; k < descs; k++) {
            nixlMetaDesc d;
            d.addr = reinterpret_cast<uintptr_t>(buf_.data() + k * desc_size);
            d.len = desc_size;
            d.devId = 0;
            d.metadataP = local_md_;
            src_.addDesc(d);
            d.addr = reinterpret_cast<uintptr_t>(buf_.data() + (descs + k) * desc_size);
            d.metadataP = remote_md_;
            dst_.addDesc(d);
        }
    }

    ~SelfWrite() {
        engine_->unloadMD(remote_md_);
        engine_->deregisterMem(local_md_);
        engine_.reset();
    }

    nixlLibfabricEngine &
    engine() {
        return *engine_;
    }

    nixl_status_t
    prep(nixlBackendReqH *&handle) {
        nixl_opt_b_args_t opt;
        opt.hasNotif = false;
        return engine_->prepXfer(NIXL_WRITE, src_, dst_, kAgent, handle, &opt);
    }

    nixl_status_t
    post(nixlBackendReqH *handle) {
        nixl_opt_b_args_t opt;
        opt.hasNotif = false;
        return engine_->postXfer(NIXL_WRITE, src_, dst_, kAgent, handle, &opt);
    }

    // Poll checkXfer until it leaves NIXL_IN_PROG or the deadline passes.
    nixl_status_t
    wait(nixlBackendReqH *handle, nixl_status_t status) {
        const auto deadline = steady_clock::now() + kDeadline;
        while (status == NIXL_IN_PROG && steady_clock::now() < deadline) {
            this_thread::sleep_for(milliseconds(1));
            status = engine_->checkXfer(handle);
        }
        return status;
    }

    // Retry releaseReqH (as the core does on NIXL_ERR_REPOST_ACTIVE) until it succeeds.
    bool
    releaseEventually(nixlBackendReqH *handle) {
        const auto deadline = steady_clock::now() + kDeadline;
        while (steady_clock::now() < deadline) {
            engine_->checkXfer(handle); // progress, as a caller polling status would
            if (engine_->releaseReqH(handle) == NIXL_SUCCESS) {
                return true;
            }
            this_thread::sleep_for(milliseconds(1));
        }
        return false;
    }

private:
    size_t descs_;
    size_t desc_size_;
    unique_ptr<nixlLibfabricEngine> engine_;
    vector<uint8_t> buf_;
    nixlBackendMD *local_md_ = nullptr;
    nixlBackendMD *remote_md_ = nullptr;
    nixl_meta_dlist_t src_{DRAM_SEG};
    nixl_meta_dlist_t dst_{DRAM_SEG};
};

void
testReleaseDeferredWhileInFlight(bool progress_thread) {
    const string tag = string("release_deferred pt=") + (progress_thread ? "on" : "off");
    nixl_b_params_t params;
    SelfWrite w(params, progress_thread, 4, 4096);
    nixlBackendReqH *handle = nullptr;
    nixl_exit_on_failure(w.prep(handle) == NIXL_SUCCESS, "prepXfer failed", kAgent);

    mock_loopback_arm(-1, 0);
    mock_loopback_hold_completions();
    const nixl_status_t post = w.post(handle);
    check(post == NIXL_IN_PROG, tag + ": postXfer in progress while completions are held");
    check(w.engine().checkXfer(handle) == NIXL_IN_PROG, tag + ": checkXfer in progress");
    check(w.engine().releaseReqH(handle) == NIXL_IN_PROG,
          tag + ": releaseReqH refused while writes are in flight");
    // With the progress thread on, the writes are posted from its queue, so wait until all 4
    // reached the mock (and were held) before letting their completions through.
    const auto deadline = steady_clock::now() + kDeadline;
    while (mock_loopback_held_count() < 4 && steady_clock::now() < deadline) {
        this_thread::sleep_for(milliseconds(1));
    }
    check(w.engine().releaseReqH(handle) == NIXL_IN_PROG,
          tag + ": releaseReqH still refused once all writes are posted");
    check(mock_loopback_release_held() == 4, tag + ": all 4 local completions were held");
    check(w.wait(handle, NIXL_IN_PROG) == NIXL_SUCCESS, tag + ": transfer completes");
    check(w.engine().releaseReqH(handle) == NIXL_SUCCESS, tag + ": releaseReqH frees it after");
}

void
testPartialPostCount(bool pool) {
    const string tag = string("partial_post ") + (pool ? "pool" : "inline");
    nixl_b_params_t params;
    if (pool) {
        params["num_threads"] = "4";
        params["split_batch_size"] = "1";
    }
    // Progress thread off: postXfer posts each write directly, so the mock can refuse one.
    const size_t descs = 16;
    SelfWrite w(params, /*progress_thread=*/false, descs, 4096);
    nixlBackendReqH *handle = nullptr;
    nixl_exit_on_failure(w.prep(handle) == NIXL_SUCCESS, "prepXfer failed", kAgent);

    mock_loopback_arm(-1, 0);
    mock_loopback_fail_post(5);
    const nixl_status_t post = w.post(handle);
    const long accepted = mock_loopback_writes_accepted();
    mock_loopback_fail_post(-1);
    check(post != NIXL_SUCCESS && post != NIXL_IN_PROG, tag + ": postXfer reports the failure");
    check(accepted > 0 && accepted < static_cast<long>(descs),
          tag + ": some writes were accepted before the refusal (" + to_string(accepted) + ")");
    auto *bh = static_cast<nixlLibfabricBackendH *>(handle);
    check(bh->get_submitted_requests_count() == static_cast<size_t>(accepted),
          tag + ": handle expects exactly the accepted writes");
    check(w.releaseEventually(handle), tag + ": handle completes and is released");
}

// Persistent EAGAIN on a notification: bounded -> fails near the bound; transient -> succeeds.
void
testSendBound() {
    {
        nixl_b_params_t params;
        params["send_eagain_timeout_ms"] = "200";
        SelfWrite w(params, /*progress_thread=*/false, 1, 4096);
        mock_loopback_notif_eagain_for(seconds(5));
        const auto t0 = steady_clock::now();
        const nixl_status_t st = w.engine().genNotif(kAgent, "bounded");
        const auto ms = duration_cast<milliseconds>(steady_clock::now() - t0).count();
        mock_loopback_notif_eagain_for(milliseconds(0));
        check(st == NIXL_ERR_BACKEND, "send_bound 200ms: persistent EAGAIN fails the send");
        check(ms >= 200 && ms < 2000, "send_bound 200ms: gave up after " + to_string(ms) + " ms");
    }
    {
        nixl_b_params_t params;
        params["send_eagain_timeout_ms"] = "2000";
        SelfWrite w(params, /*progress_thread=*/false, 1, 4096);
        mock_loopback_notif_eagain_for(milliseconds(100));
        const nixl_status_t st = w.engine().genNotif(kAgent, "transient");
        check(st == NIXL_SUCCESS, "send_bound 2000ms: EAGAIN shorter than the bound succeeds");
    }
    {
        nixl_b_params_t params; // default 0: unbounded
        SelfWrite w(params, /*progress_thread=*/false, 1, 4096);
        mock_loopback_notif_eagain_for(milliseconds(300));
        const auto t0 = steady_clock::now();
        const nixl_status_t st = w.engine().genNotif(kAgent, "unbounded");
        const auto ms = duration_cast<milliseconds>(steady_clock::now() - t0).count();
        check(st == NIXL_SUCCESS && ms >= 300,
              "send_bound default: keeps retrying past 300 ms of EAGAIN (" + to_string(ms) +
                  " ms)");
    }
}

// Two engines; every handshake is lost, so connect() waits for the full handshake bound.
nixl_status_t
connectWithLostHandshakes(nixl_b_params_t &params, long long &elapsed_ms) {
    auto a = makeEngine("HsA", params, /*progress_thread=*/false);
    auto b = makeEngine("HsB", params, /*progress_thread=*/false);
    mock_loopback_drop_handshakes(true);
    string conn_a, conn_b;
    nixl_exit_on_failure(a->getConnInfo(conn_a) == NIXL_SUCCESS, "getConnInfo(A) failed", "HsA");
    nixl_exit_on_failure(b->getConnInfo(conn_b) == NIXL_SUCCESS, "getConnInfo(B) failed", "HsB");
    nixl_exit_on_failure(
        a->loadRemoteConnInfo("HsB", conn_b) == NIXL_SUCCESS, "loadRemoteConnInfo failed", "HsA");
    const auto t0 = steady_clock::now();
    const nixl_status_t st = a->connect("HsB");
    elapsed_ms = duration_cast<milliseconds>(steady_clock::now() - t0).count();
    mock_loopback_drop_handshakes(false);
    return st;
}

void
testHandshakeBound() {
    {
        nixl_b_params_t params;
        params["handshake_timeout_s"] = "1";
        long long ms = 0;
        const nixl_status_t st = connectWithLostHandshakes(params, ms);
        check(st == NIXL_ERR_REMOTE_DISCONNECT, "handshake 1s: connect fails");
        check(ms >= 1000 && ms < 5000, "handshake 1s: failed after " + to_string(ms) + " ms");
    }
    {
        // The environment variable wins over the backend parameter.
        nixl_b_params_t params;
        params["handshake_timeout_s"] = "30";
        setenv("NIXL_LIBFABRIC_HANDSHAKE_TIMEOUT_S", "1", 1);
        long long ms = 0;
        const nixl_status_t st = connectWithLostHandshakes(params, ms);
        unsetenv("NIXL_LIBFABRIC_HANDSHAKE_TIMEOUT_S");
        check(st == NIXL_ERR_REMOTE_DISCONNECT && ms < 5000,
              "handshake env: env 1s overrides param 30s (" + to_string(ms) + " ms)");
    }
}

void
testOutOfRangeFallsBack() {
    // 0 and values that do not fit the deadline arithmetic fall back to 60 s. Accepted as is, both
    // make the deadline already past, so connect() fails at once; with the fallback it is still
    // waiting after 2 s. Run it on a thread, then let a late handshake through to finish it.
    for (const char *value : {"0", "18446744073709551615"}) {
        nixl_b_params_t params;
        params["handshake_timeout_s"] = value;
        auto a = makeEngine("RgA", params, /*progress_thread=*/false);
        auto b = makeEngine("RgB", params, /*progress_thread=*/false);
        string conn_a, conn_b;
        nixl_exit_on_failure(a->getConnInfo(conn_a) == NIXL_SUCCESS, "getConnInfo failed", "RgA");
        nixl_exit_on_failure(b->getConnInfo(conn_b) == NIXL_SUCCESS, "getConnInfo failed", "RgB");
        mock_loopback_drop_handshakes(true);
        nixl_exit_on_failure(a->loadRemoteConnInfo("RgB", conn_b) == NIXL_SUCCESS,
                             "loadRemoteConnInfo failed",
                             "RgA");
        atomic<bool> done{false};
        nixl_status_t st = NIXL_IN_PROG;
        thread connector([&]() {
            st = a->connect("RgB");
            done = true;
        });
        this_thread::sleep_for(seconds(2));
        const bool still_waiting = !done;
        // B learns A now; its handshake to A is delivered and completes A's wait. With the
        // progress thread off, A's connect() progresses its own rails while it waits.
        mock_loopback_drop_handshakes(false);
        nixl_exit_on_failure(b->loadRemoteConnInfo("RgA", conn_a) == NIXL_SUCCESS,
                             "loadRemoteConnInfo failed",
                             "RgB");
        connector.join();
        check(still_waiting && st == NIXL_SUCCESS,
              string("range: handshake_timeout_s=") + value + " falls back to 60 s");
    }
    {
        // A send bound that does not fit the deadline arithmetic falls back to the default
        // (unbounded); accepted as is, the deadline is already past and the first EAGAIN fails.
        nixl_b_params_t params;
        params["send_eagain_timeout_ms"] = "18446744073709551615";
        SelfWrite w(params, /*progress_thread=*/false, 1, 4096);
        mock_loopback_notif_eagain_for(milliseconds(100));
        check(w.engine().genNotif(kAgent, "huge") == NIXL_SUCCESS,
              "range: send_eagain_timeout_ms=SIZE_MAX falls back to unbounded");
    }
}

} // namespace

int
main() {
    mock_loopback_install();

    testReleaseDeferredWhileInFlight(/*progress_thread=*/true);
    testReleaseDeferredWhileInFlight(/*progress_thread=*/false);
    testPartialPostCount(/*pool=*/false);
    testPartialPostCount(/*pool=*/true);
    testSendBound();
    testHandshakeBound();
    testOutOfRangeFallsBack();

    if (failures) {
        cerr << failures << " check(s) failed" << endl;
        return 1;
    }
    cout << "libfabric_failure_bounds_test OK" << endl;
    return 0;
}
