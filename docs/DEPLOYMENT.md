# Deployment Plan

# 部署方案与原型落地说明

This document explains how the current defense should be deployed in practice and how it should be described in the paper.

本文档回答两个问题：

1. 这个防御在真实受控场景下应该怎么部署。
2. 论文里应该怎样描述这个部署边界，才能技术上自洽、实现上可落地。

## 1. Deployment Boundary | 系统边界

The intended deployment model is:

- both communication endpoints are controlled,
- a local defense component is deployable at both ends,
- intermediate routers and middleboxes only forward packets,
- the original protected traffic is restored before the receiver-side application stack parses it.

也就是说，本工作不是“让公网任意第三方服务器直接理解被扰动后的 payload”，而是：

- `发送端可部署`
- `接收端可部署`
- `中间网络不需要理解扰动`
- `接收端在上层协议解析前先复原`

This is best described as a `protected overlay channel` between two controlled endpoints.

论文里最合适的叫法是：

- `overlay tunnel`
- `endpoint defense proxy`
- `two-ended deployable payload morphing layer`

## 2. Core Deployment Idea | 核心部署思路

### Sender Side

1. local applications generate normal encrypted traffic,
2. the sender-side proxy intercepts the outbound flow,
3. the proxy extracts the protected encrypted payload bytes,
4. the proxy applies the reversible morphing transform using the shared secret,
5. the morphed outer payload is then sent across the network.

### Receiver Side

1. the receiver-side proxy receives the morphed packets,
2. it identifies the defense session and packet order context,
3. it restores the original encrypted payload,
4. it reinjects or forwards the restored packet stream locally,
5. the application or protected upper-layer stack then processes the restored traffic normally.

关键点只有一个：

`扰动发生在发送端出站之前，复原发生在接收端上层解析之前。`

## 3. Recommended Architecture | 推荐架构

The most realistic current design is:

- `App`
- `Local capture / redirect`
- `Sender defense proxy`
- `Overlay transport`
- `Receiver defense proxy`
- `Local reinjection / forwarding`
- `Protected service`

Recommended practical forms:

- local VPN
- `TUN/TAP`
- sidecar proxy
- transparent redirection with policy routing

For the current paper scope, the best primary deployment story is:

- `transparent local proxy + overlay tunnel`

因为它同时满足：

- 双端可控
- 可以在协议栈前后接管流量
- 不要求公网中间设备配合
- 便于说明可逆恢复过程

## 4. Packet Processing Path | 数据包处理路径

### Option A: Flow-level overlay tunnel

This is the preferred paper story.

1. original application traffic is captured locally,
2. the proxy encapsulates the protected payload into an overlay message,
3. reversible morphing is applied to the overlay payload,
4. overlay packets traverse the network,
5. the receiver proxy reverses the morphing,
6. the original protected traffic is reconstructed and forwarded locally.

Advantages:

- easiest to make reversible,
- easiest to maintain business correctness,
- easiest to reason about packet ordering and session state,
- easiest to evolve into a prototype.

Tradeoff:

- this is no longer “edit arbitrary Internet packets in place”,
- instead it is a `defense-managed outer channel`.

### Option B: In-place packet rewriting before protocol stack transmission

This is stronger but harder.

1. intercept locally generated packets,
2. rewrite target payload bytes in place,
3. transmit the rewritten packets,
4. receiver restores bytes before handing them upward.

Advantages:

- closer to a low-level packet defense.

Problems:

- packet ordering and flow state are harder,
- fragmentation / reassembly handling is harder,
- implementation complexity is higher,
- debugging cost is much higher.

For the current repository and paper stage, `Option A` should be the primary deployment claim.

## 5. What the Proxy Must Know | 代理必须维护什么状态

The sender and receiver proxies must share:

- a secret key,
- a session identifier,
- a packet or record ordering rule,
- a block size,
- an edit fraction or defense budget,
- the reversible transform mode.

Per flow or per tunnel session, the defense should maintain:

- session ID
- direction bit
- packet counter
- transform context

These values are needed because the morphing is keyed and order-sensitive.

## 6. How Restoration Works | 复原如何完成

The receiver can restore the original encrypted payload if:

1. it knows the same secret,
2. it reconstructs the same packet context,
3. it applies the inverse transform in the correct order.

For the current `xor + shuffle` family, restoration is:

1. recompute the keyed permutation,
2. apply the inverse permutation,
3. regenerate the same keyed XOR stream,
4. XOR again to recover the original payload bytes.

这也是为什么论文里要强调：

- `reversible`
- `same-length`
- `receiver-side recovery before parsing`

## 7. Where to Hook the Traffic | 在哪里接管流量

### Sender host

Recommended hook points:

- TUN interface
- local VPN stack
- transparent proxy redirect
- eBPF / packet filter based redirection if available later

### Receiver host

Recommended hook points:

- TUN receive path
- local defense daemon before reinjection
- local service-side transparent interception

For the prototype, `TUN/TAP or local VPN` is the cleanest choice.

## 8. Prototype Recommendation | 原型实现建议

The prototype should be a `two-process` or `two-daemon` system:

- `sender_proxy`
- `receiver_proxy`

### Sender proxy responsibilities

- capture outbound traffic,
- packetize or frame the protected bytes,
- apply reversible morphing,
- send overlay packets.

### Receiver proxy responsibilities

- receive overlay packets,
- restore original bytes,
- reconstruct packets or byte stream,
- forward locally.

### Minimal viable prototype

Stage 1:

- read bytes from local client stream,
- frame into fixed-size chunks,
- apply reversible morphing,
- send to receiver over TCP or UDP,
- restore and write to local destination.

Stage 2:

- replace manual framing with TUN/TAP traffic interception,
- support multiple flows,
- support bidirectional sessions,
- add sequence handling and retransmission safety.

Stage 3:

- optimize MTU handling,
- support realistic concurrent sessions,
- benchmark delay / throughput / recovery correctness.

## 9. MTU and Fragmentation | MTU 与分片

This matters in deployment even though it is not the current main evaluation axis.

If you use an overlay tunnel, the outer encapsulation adds overhead, so you should:

- keep payload expansion small,
- prefer same-length transforms internally,
- account for tunnel headers,
- cap framed chunk size below path MTU.

Recommended practical rule:

- keep defense-side framing conservative,
- do not let the outer packet exceed the typical safe MTU budget.

For the current paper, you can state:

> the deployed prototype uses a same-length reversible transform on the protected payload and keeps additional framing overhead bounded by the overlay transport design.

## 10. Delay and Cost | 时延与开销

Deployment cost should be reported in at least three forms:

- perturbation cost
- added latency
- bandwidth overhead

### Perturbation cost

Already supported in the repository:

- touched ratio
- value-change ratio
- position-change ratio

### System cost

Should be added in the prototype phase:

- per-packet processing time
- end-to-end RTT increase
- throughput drop
- tunnel framing overhead

## 11. Failure Handling | 异常与失败处理

A deployable proxy should define behavior for:

- out-of-order packets
- missing packets
- session desynchronization
- key mismatch
- tunnel reset

Recommended conservative behavior:

- fail closed for undecodable defense frames,
- log and drop malformed protected packets,
- support explicit session reset.

## 12. What to Claim in the Paper | 论文里应该怎么写

Recommended wording:

> We consider a controlled two-endpoint deployment model in which both communication endpoints can run a lightweight defense proxy. The sender-side proxy morphs protected encrypted payload bytes before transmission, while the receiver-side proxy restores the original payload before local protocol parsing. Intermediate network devices are not required to interpret the transform and simply forward the defense-managed outer traffic.

中文建议表述：

> 本文考虑一种受控双端部署模型，通信双方端点均可部署轻量级防御代理。发送端代理在流量发出前对受保护的加密 payload 进行可逆扰动，接收端代理在本地协议解析前将其恢复为原始加密 payload。中间网络设备无需理解该扰动，仅对外层承载流量进行正常转发。

Recommended non-claims:

- do not claim compatibility with arbitrary third-party servers without a receiver-side defense component,
- do not claim universal Internet deployment,
- do not claim robustness to packet-length or timing side channels unless evaluated.

## 13. Near-Term Engineering Plan | 近期工程计划

The most reasonable next implementation sequence is:

1. keep the current offline dataset and classifier pipeline as the evaluation backbone,
2. implement a minimal sender/receiver socket-based overlay prototype,
3. add framed chunk restoration and correctness tests,
4. move to `TUN/TAP` interception,
5. measure latency, throughput, and recovery success,
6. finally study side-channel-aware extensions.

## 14. Mapping to This Repository | 与当前仓库的对应关系

Already implemented:

- reversible payload morphing primitives,
- payload extraction and packet rewrite support,
- offline classifier evaluation,
- multiple attack models,
- perturbation-cost accounting.

Not yet implemented:

- full online sender proxy,
- full online receiver proxy,
- overlay framing protocol,
- TUN/TAP session manager,
- online latency benchmark harness.

So the correct status is:

- `offline defense pipeline: implemented`
- `deployment architecture: specified`
- `online two-endpoint prototype: planned, partially scaffolded by current reversible morphing components`
