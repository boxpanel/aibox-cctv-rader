// C++ Tracker Core 离线 Golden Test harness：读 tools/tracker_golden.py 生成的 input.txt，
// 用 tracker_core.h 跑同样序列并输出与 Python 基准同格式的轨迹状态，供逐帧数值比对。
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "../app/native/tracker_core.h"

static std::vector<ftcore::Det> read_dets(std::istream& in, int count) {
    std::vector<ftcore::Det> dets;
    dets.reserve((size_t)count);
    for (int i = 0; i < count; i++) {
        char tag = 0;
        in >> tag;  // 'D'
        if (!in || tag != 'D') break;
        ftcore::Det d;
        in >> d.cls >> d.b[0] >> d.b[1] >> d.b[2] >> d.b[3] >> d.conf >> d.source;
        if (d.source == "-") d.source.clear();
        dets.push_back(d);
    }
    return dets;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "usage: tracker_core_harness <input.txt> <output.txt>\n";
        return 2;
    }
    std::ifstream in(argv[1]);
    std::ofstream out(argv[2]);
    if (!in || !out) {
        std::cerr << "open failed\n";
        return 2;
    }
    out << std::setprecision(17);
    ftcore::TrackerCore core(0.3, 0.45, 0.15, 3, 1920.0, 1080.0, 4.0,
                             2500.0, 25.0, true);
    std::string line;
    while (true) {
        // 逐行解析：帧头 F 后紧跟若干 D（用 getline 避免跨帧误读）
        if (!std::getline(in, line)) break;
        if (line.empty()) continue;
        std::istringstream hs(line);
        char tag = 0;
        hs >> tag;
        if (tag != 'F') continue;
        int idx = 0;
        double now = 0.0, ts = 0.0, cam_x = 0.0, cam_y = 0.0;
        hs >> idx >> now >> ts >> cam_x >> cam_y;
        std::vector<ftcore::Det> dets;
        while (in.peek() == 'D') {
            std::string dl;
            if (!std::getline(in, dl)) break;
            std::istringstream ds(dl);
            char dt = 0;
            ds >> dt;
            ftcore::Det d;
            ds >> d.cls >> d.b[0] >> d.b[1] >> d.b[2] >> d.b[3] >> d.conf >> d.source;
            if (d.source == "-") d.source.clear();
            dets.push_back(d);
        }
        auto res = core.update(dets, now, ts, cam_x, cam_y, false);
        out << "F " << idx << " " << res.frame_dt << "\n";
        for (const auto& t : res.states) {
            out << "T " << t.id << " " << t.bbox[0] << " " << t.bbox[1] << " "
                << t.bbox[2] << " " << t.bbox[3] << " " << t.vel[0] << " "
                << t.vel[1] << " " << (t.active ? 1 : 0) << " "
                << (t.confirmed ? 1 : 0) << " " << t.hits << " " << t.frames << " "
                << t.detect_ts << " " << t.last_seen << " " << t.first_seen << " "
                << (t.static_lock ? 1 : 0) << " " << t.px_scale << " "
                << t.frame_dt << " " << t.vel_ts << " " << t.cls << "\n";
            for (double qdt : {0.0, 0.05, 0.12}) {
                double qts = ts + qdt;
                auto pb = core.predict_bbox(t.id, qts, 0.0, 0.0, false);
                out << "P " << t.id << " " << qts << " " << pb[0] << " "
                    << pb[1] << " " << pb[2] << " " << pb[3] << "\n";
            }
        }
        auto q = core.quality_totals();
        out << "Q " << q.lag_sum << " " << q.lag_n << " " << q.jit_sum << " "
            << q.jit_n << " " << q.hide_n << " " << q.new_n << " " << q.veh_n << "\n";
    }
    return 0;
}
