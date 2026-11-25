// Ocean for Petrel 2022 bridge used by petrel_bridge/run_petrel_qc.py
//
// Launched headless-ish by Petrel itself:
//   Petrel.exe -licensePackage <pkg> -nosplashscreen -exec <RoncadorBridge.dll> RoncadorBridge.Bridge.Run -exit
// The job description is read from the file named in the RONCADOR_BRIDGE_JOB environment variable:
//   { "project": "...QC.pet", "collection": "FaciesGAN_Roncador",
//     "origin": [x, y, -z0], "iv": [..], "jv": [..], "kv": [..],
//     "annot_origin": [il0, xl0], "annot_step": [dil, dxl],
//     "size": [ni, nj, nk], "domain": "depth",
//     "cubes": [ {"name": "VP", "file": "...f32", "template": "VelocityP"} , ... ],
//     "log": "...bridge.log" }
// Each .f32 file is little-endian float32 in (i, j, k) C order (i = inline, j = crossline, k = sample).

using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.RegularExpressions;
using Slb.Ocean.Basics;
using Slb.Ocean.Core;
using Slb.Ocean.Geometry;
using Slb.Ocean.Petrel;
using Slb.Ocean.Petrel.DomainObject;
using Slb.Ocean.Petrel.DomainObject.Seismic;

namespace RoncadorBridge
{
    public static class Bridge
    {
        const int ExitOk = 10000, ExitError = 10001;   // Petrel requires custom -exec codes in [10000, 20000]
        static StreamWriter _log;

        static void Log(string msg)
        {
            var line = DateTime.Now.ToString("HH:mm:ss ") + msg;
            _log?.WriteLine(line);
            _log?.Flush();
            try { PetrelLogger.InfoOutputWindow(line); } catch { }
        }

        static readonly string PublicDir =
            Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.CommonDocuments), "..", "RoncadorBridge");

        static void Marker(string text)
        {
            try
            {
                Directory.CreateDirectory(PublicDir);
                File.AppendAllText(Path.Combine(PublicDir, "bridge_trace.txt"),
                    DateTime.Now.ToString("yyyy-MM-dd HH:mm:ss ") + text + Environment.NewLine);
            }
            catch { }
        }

        public static void Run()
        {
            int code = ExitOk;
            Marker("Run() entered, pid=" + System.Diagnostics.Process.GetCurrentProcess().Id);
            var jobPath = Environment.GetEnvironmentVariable("RONCADOR_BRIDGE_JOB");
            if (string.IsNullOrEmpty(jobPath))
            {
                var p = Path.Combine(PublicDir, "job_path.txt");
                if (File.Exists(p)) jobPath = File.ReadAllText(p).Trim();
            }
            Marker("job=" + jobPath);
            try
            {
                var job = MiniJson.Parse(File.ReadAllText(jobPath)) as Dictionary<string, object>;
                _log = new StreamWriter((string)job["log"], false);
                Log("job " + jobPath);

                var ps = PetrelSystem.ProjectService;
                // Petrel starts with an empty untitled project: always open the requested one.
                if (job.ContainsKey("project"))
                {
                    Log("opening " + job["project"]);
                    ps.OpenPrimaryProject((string)job["project"]);
                }
                var project = PetrelProject.PrimaryProject;
                Log("project: " + project.Name);

                if (job.ContainsKey("inventory_only"))
                {
                    var sr0 = SeismicRoot.Get(project);
                    if (sr0.HasSeismicProject)
                        foreach (var c in sr0.SeismicProject.SeismicCollections)
                            Log("seismic collection: " + c.Name);
                    PetrelSystem.SetExecReturnCode(ExitOk);
                    return;
                }

                string action = job.ContainsKey("action") ? (string)job["action"] : "load_cubes";
                if (action == "prepare_objects")
                {
                    ObjectModeling.Prepare(job, project, Log);
                    ps.SavePrimaryProject();
                    Log("project saved");
                    return;
                }
                if (action == "run_workflow")
                {
                    ObjectModeling.RunWorkflow(job, project, Log);
                    if (job.ContainsKey("save") && (bool)job["save"]) { ps.SavePrimaryProject(); Log("project saved"); }
                    return;
                }

                double[] D(string k) => ((List<object>)job[k]).Select(Convert.ToDouble).ToArray();
                var size = D("size"); var o = D("origin"); var iv = D("iv"); var jv = D("jv"); var kv = D("kv");
                var ao = D("annot_origin"); var ast = D("annot_step");
                var idx = new Index3((int)size[0], (int)size[1], (int)size[2]);
                var domain = ((string)job["domain"]) == "time" ? Domain.ELEVATION_TIME : Domain.ELEVATION_DEPTH;

                SeismicCollection coll;
                using (var t = DataManager.NewTransaction())
                {
                    var sr = SeismicRoot.Get(project);
                    t.Lock(sr);
                    var sp = sr.GetOrCreateSeismicProject();
                    t.Lock(sp);
                    coll = sp.CreateSeismicCollection((string)job["collection"]);
                    t.Commit();
                }
                Log("collection created: " + coll.Name);

                foreach (Dictionary<string, object> c in (List<object>)job["cubes"])
                {
                    string name = (string)c["name"], file = (string)c["file"];
                    Template tpl = PickTemplate(c.ContainsKey("template") ? (string)c["template"] : "");
                    long n = (long)idx.I * idx.J * idx.K;
                    if (new FileInfo(file).Length != n * 4)
                        throw new InvalidDataException($"{file}: {new FileInfo(file).Length} bytes, expected {n * 4}");
                    float mn, mx;
                    if (c.ContainsKey("range"))          // large cubes: range given by the job, data streamed
                    {
                        var rg = ((List<object>)c["range"]).Select(Convert.ToDouble).ToArray();
                        mn = (float)rg[0]; mx = (float)rg[1];
                    }
                    else
                    {
                        var data = ReadF32(file, n);
                        mn = data.Where(v => !float.IsNaN(v)).Min(); mx = data.Where(v => !float.IsNaN(v)).Max();
                    }
                    using (var t = DataManager.NewTransaction())
                    using (var fs = new FileStream(file, FileMode.Open, FileAccess.Read, FileShare.Read, 1 << 22))
                    using (var br = new BinaryReader(fs))
                    {
                        t.Lock(coll);
                        var cube = coll.CreateSeismicCube(idx,
                            new Point3(o[0], o[1], o[2]),
                            new Vector3(iv[0], iv[1], iv[2]), new Vector3(jv[0], jv[1], jv[2]), new Vector3(kv[0], kv[1], kv[2]),
                            new Index2((int)ao[0], (int)ao[1]), new Index2((int)ast[0], (int)ast[1]),
                            typeof(float), domain, tpl, new Range1<double>(mn, mx));
                        cube.Name = name;
                        long p = 0;
                        var line = new float[(long)idx.J * idx.K];
                        var buf = new byte[line.Length * 4];
                        for (int i = 0; i < idx.I; i++)
                        {
                            int got = 0;
                            while (got < buf.Length) { int r = br.Read(buf, got, buf.Length - got); if (r <= 0) break; got += r; }
                            Buffer.BlockCopy(buf, 0, line, 0, buf.Length);
                            for (int j = 0; j < idx.J; j++)
                            {
                                ITrace tr = cube.GetTrace(i, j);
                                long b = (long)j * idx.K;
                                for (int k = 0; k < idx.K; k++) tr[k] = line[b + k];
                                p++;
                            }
                            if (i % 50 == 0) Log($"  {name}: inline {i}/{idx.I}");
                        }
                        t.Commit();
                        Log($"cube {name}: {idx.I}x{idx.J}x{idx.K} range [{mn}, {mx}] traces={p}");
                    }
                }
                ps.SavePrimaryProject();
                Log("project saved");
            }
            catch (Exception ex)
            {
                code = ExitError;
                Log("ERROR " + ex);
                Marker("ERROR " + ex);
            }
            finally
            {
                try { PetrelSystem.SetExecReturnCode(code); } catch { }
                _log?.Dispose();
            }
        }

        static Template PickTemplate(string name)
        {
            switch (name)
            {
                case "VelocityP": return PetrelProject.WellKnownTemplates.GeophysicalGroup.VelocityP;
                case "VelocityS": return PetrelProject.WellKnownTemplates.GeophysicalGroup.VelocityS;
                case "RockDensity": return PetrelProject.WellKnownTemplates.GeophysicalGroup.RockDensity;
                case "Porosity": return PetrelProject.WellKnownTemplates.PetrophysicalGroup.Porosity;
                case "SaturationWater": return PetrelProject.WellKnownTemplates.PetrophysicalGroup.SaturationWater;
                case "LithologyFraction": return PetrelProject.WellKnownTemplates.PetrophysicalGroup.LithologyFraction;
                default: return PetrelProject.WellKnownTemplates.SeismicColorGroup.SeismicDefault;
            }
        }

        static float[] ReadF32(string path, long n)
        {
            var bytes = File.ReadAllBytes(path);
            if (bytes.LongLength != n * 4) throw new InvalidDataException($"{path}: {bytes.LongLength} bytes, expected {n * 4}");
            var a = new float[n];
            Buffer.BlockCopy(bytes, 0, a, 0, bytes.Length);
            return a;
        }
    }

    /// Minimal JSON reader (objects, arrays, strings, numbers, bool, null) to avoid extra dependencies.
    static class MiniJson
    {
        public static object Parse(string s) { int i = 0; var v = Val(s, ref i); return v; }
        static void Ws(string s, ref int i) { while (i < s.Length && char.IsWhiteSpace(s[i])) i++; }
        static object Val(string s, ref int i)
        {
            Ws(s, ref i);
            char c = s[i];
            if (c == '{')
            {
                var d = new Dictionary<string, object>(); i++;
                Ws(s, ref i); if (s[i] == '}') { i++; return d; }
                while (true)
                {
                    Ws(s, ref i); var k = (string)Val(s, ref i); Ws(s, ref i); i++; // ':'
                    d[k] = Val(s, ref i); Ws(s, ref i);
                    if (s[i++] == '}') return d;
                }
            }
            if (c == '[')
            {
                var l = new List<object>(); i++;
                Ws(s, ref i); if (s[i] == ']') { i++; return l; }
                while (true) { l.Add(Val(s, ref i)); Ws(s, ref i); if (s[i++] == ']') return l; }
            }
            if (c == '"')
            {
                var sb = new System.Text.StringBuilder(); i++;
                while (s[i] != '"')
                {
                    if (s[i] == '\\') { i++; char e = s[i]; sb.Append(e == 'n' ? '\n' : e == 't' ? '\t' : e == 'u' ? (char)Convert.ToInt32(s.Substring(i + 1, 4), 16) : e); if (e == 'u') i += 4; }
                    else sb.Append(s[i]);
                    i++;
                }
                i++; return sb.ToString();
            }
            if (s.Substring(i).StartsWith("true")) { i += 4; return true; }
            if (s.Substring(i).StartsWith("false")) { i += 5; return false; }
            if (s.Substring(i).StartsWith("null")) { i += 4; return null; }
            var m = Regex.Match(s.Substring(i), @"^-?\d+(\.\d+)?([eE][+-]?\d+)?");
            i += m.Length;
            return double.Parse(m.Value, System.Globalization.CultureInfo.InvariantCulture);
        }
    }
}
