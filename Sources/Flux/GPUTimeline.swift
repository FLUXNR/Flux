import Foundation
import Metal

/// Records the GPU execution intervals (MTLCommandBuffer gpuStartTime…gpuEndTime, host seconds) of the app's GPU work
/// so the stats can show what a frame generation really costs and how much of its GPU span overlapped our other GPU
/// work (the real frame's picture pass on its own queue, replay/recorder copies).
///
/// Thread-safe; `note` is called from Metal completion threads / the frame-gen and capture queues, `drain` from the
/// stats timer. Costs one lock + an append per command buffer.
final class GPUTimeline {
    static let shared = GPUTimeline()
    enum Kind: Int { case gen = 0, post = 1, copy = 2 }

    private struct Span { var start: Double; var end: Double }
    private let lock = NSLock()
    private var spans: [[Span]] = [[], [], []]

    /// Call after the command buffer completed.
    func note(_ kind: Kind, _ cb: MTLCommandBuffer) {
        let s = cb.gpuStartTime, e = cb.gpuEndTime
        guard s > 0, e > s else { return }
        lock.lock()
        spans[kind.rawValue].append(Span(start: s, end: e))
        if spans[kind.rawValue].count > 512 { spans[kind.rawValue].removeFirst(256) }   // nobody draining (Direct)
        lock.unlock()
    }

    struct Report {
        var gens = 0, posts = 0, copies = 0
        var genMs = 0.0             // mean GPU span per generation
        var overlapMs = 0.0         // mean part of that span during which a picture pass or copy was also on the GPU
        var genExclusiveMs = 0.0    // genMs − overlapMs (lower bound of the generation's exclusive GPU cost)
        var postMs = 0.0            // mean GPU span per picture pass
        var copyMs = 0.0            // mean GPU span per replay/recorder copy
    }

    /// Means for everything recorded since the last call; clears the record.
    func drain() -> Report {
        lock.lock()
        let gen = spans[0], post = spans[1], copy = spans[2]
        spans = [[], [], []]
        lock.unlock()

        var r = Report()
        r.gens = gen.count; r.posts = post.count; r.copies = copy.count
        func meanMs(_ a: [Span]) -> Double {
            a.isEmpty ? 0 : a.reduce(0) { $0 + ($1.end - $1.start) } / Double(a.count) * 1000
        }
        r.genMs = meanMs(gen); r.postMs = meanMs(post); r.copyMs = meanMs(copy)
        guard !gen.isEmpty else { return r }

        // Union of the other spans, then the intersection of each generation span with it.
        var others = (post + copy).sorted { $0.start < $1.start }
        var merged: [Span] = []
        merged.reserveCapacity(others.count)
        for o in others {
            if let last = merged.last, o.start <= last.end { merged[merged.count - 1].end = max(last.end, o.end) }
            else { merged.append(o) }
        }
        others.removeAll()
        var overlap = 0.0
        for g in gen {
            for m in merged where m.end > g.start && m.start < g.end {
                overlap += min(m.end, g.end) - max(m.start, g.start)
            }
        }
        r.overlapMs = overlap / Double(gen.count) * 1000
        r.genExclusiveMs = max(0, r.genMs - r.overlapMs)
        return r
    }
}
