// Object-modelling support for the Roncador FaciesGAN bridge.
//
// prepare_objects : creates a stratigraphically flattened box grid, a facies property with the
//                   upscaled well facies (cells flagged as upscaled) and a sand-fraction trend property.
// run_workflow    : runs a user-built Petrel workflow (Facies modeling -> Object modeling) N times with
//                   different seeds and exports every realisation as int8 in (il, xl, k_top) order.
//
// Index convention exchanged with Python: (il, xl, k) with il = inline index (Y decreasing),
// xl = crossline index (X increasing), k = layer from the top. The mapping to the Petrel grid (I, J, K)
// is detected from the created grid geometry, so it does not depend on Petrel's internal axis order.

using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using Slb.Ocean.Basics;
using Slb.Ocean.Core;
using Slb.Ocean.Geometry;
using Slb.Ocean.Petrel;
using Slb.Ocean.Petrel.DomainObject;
using Slb.Ocean.Petrel.DomainObject.PillarGrid;
using Slb.Ocean.Petrel.Workflow;

namespace RoncadorBridge
{
    static class ObjectModeling
    {
        class AxisMap
        {
            // for each of our axes (il, xl, k): which grid axis (0=I,1=J,2=K) and whether it is reversed
            public int[] Axis = new int[3];
            public bool[] Flip = new bool[3];
            public int[] N = new int[3];   // sizes along our axes
            public Index3 ToGrid(int il, int xl, int k)
            {
                var v = new int[3];
                int[] ours = { il, xl, k };
                for (int a = 0; a < 3; a++) v[Axis[a]] = Flip[a] ? N[a] - 1 - ours[a] : ours[a];
                return new Index3(v[0], v[1], v[2]);
            }
        }

        static AxisMap DetectAxes(Grid grid, Action<string> log)
        {
            var n = grid.NumCellsIJK;
            var c0 = grid.GetCellCenter(new Index3(0, 0, 0));
            var dI = grid.GetCellCenter(new Index3(1, 0, 0)); var dJ = grid.GetCellCenter(new Index3(0, 1, 0));
            var dK = grid.GetCellCenter(new Index3(0, 0, 1));
            Vector3 vi = dI - c0, vj = dJ - c0, vk = dK - c0;
            Vector3[] g = { vi, vj, vk };
            int[] sizes = { n.I, n.J, n.K };
            // our axis directions: il -> -Y, xl -> +X, k -> -Z (down)
            Func<Vector3, double>[] proj = { v => -v.Y, v => v.X, v => -v.Z };
            var m = new AxisMap();
            for (int a = 0; a < 3; a++)
            {
                int best = 0; double bv = 0;
                for (int b = 0; b < 3; b++) { double p = proj[a](g[b]); if (Math.Abs(p) > Math.Abs(bv)) { bv = p; best = b; } }
                m.Axis[a] = best; m.Flip[a] = bv < 0; m.N[a] = sizes[best];
            }
            log($"grid {n.I}x{n.J}x{n.K}; il->{"IJK"[m.Axis[0]]}{(m.Flip[0] ? "(rev)" : "")} " +
                $"xl->{"IJK"[m.Axis[1]]}{(m.Flip[1] ? "(rev)" : "")} k->{"IJK"[m.Axis[2]]}{(m.Flip[2] ? "(rev)" : "")}");
            return m;
        }

        static double[] D(Dictionary<string, object> job, string k) =>
            ((List<object>)job[k]).Select(Convert.ToDouble).ToArray();

        static Grid FindGrid(Project project, string name)
        {
            var root = PillarGridRoot.Get(project);
            foreach (var mc in project.ModelCollections)
                foreach (var g in root.GetGrids(mc))
                    if (g.Name == name) return g;
            return null;
        }

        public static void Prepare(Dictionary<string, object> job, Project project, Action<string> log)
        {
            var box = D(job, "box");                 // x0, y0, z0(elev), x1, y1, z1(elev)
            var cells = D(job, "cells");             // nI(along X), nJ(along Y), nK
            string gridName = (string)job["grid"];
            Grid grid;
            using (var t = DataManager.NewTransaction())
            {
                t.Lock(project);
                var mc = project.CreateModelCollection((string)job["model_collection"]);
                t.Lock(mc);
                var root = PillarGridRoot.Get(project);
                grid = root.CreateGrid(mc, gridName, Domain.ELEVATION_DEPTH,
                    new Box3(box[0], box[1], box[2], box[3], box[4], box[5]),
                    new Index3((int)cells[0], (int)cells[1], (int)cells[2]), new Angle(0.0));
                t.Commit();
            }
            log("grid created: " + grid.Name);
            var map = DetectAxes(grid, log);
            int nil = map.N[0], nxl = map.N[1], nk = map.N[2];

            using (var t = DataManager.NewTransaction())
            {
                t.Lock(grid.PropertyCollection);
                // facies with upscaled well cells
                var fac = grid.PropertyCollection.CreateDictionaryProperty(PetrelProject.WellKnownTemplates.FaciesGroup.Facies);
                fac.Name = (string)job["facies_property"];
                var raw = File.ReadAllBytes((string)job["wells_file"]);   // int32 records: il, xl, k, code
                var ups = new List<Index3>();
                for (int p = 0; p + 16 <= raw.Length; p += 16)
                {
                    int il = BitConverter.ToInt32(raw, p), xl = BitConverter.ToInt32(raw, p + 4);
                    int k = BitConverter.ToInt32(raw, p + 8), code = BitConverter.ToInt32(raw, p + 12);
                    var c = map.ToGrid(il, xl, k);
                    fac[c] = code;
                    ups.Add(c);
                }
                fac.SetCellsUpscaled(ups);
                log($"facies property '{fac.Name}': {ups.Count} upscaled well cells");

                // probability / fraction trends (float32, il-major order)
                if (job.ContainsKey("trends"))
                    foreach (Dictionary<string, object> td in (List<object>)job["trends"])
                    {
                        var tr = grid.PropertyCollection.CreateProperty(PetrelProject.WellKnownTemplates.PetrophysicalGroup.NetGross);
                        tr.Name = (string)td["name"];
                        var b = File.ReadAllBytes((string)td["file"]);
                        long n = (long)nil * nxl * nk;
                        if (b.LongLength != n * 4) throw new InvalidDataException($"trend file has {b.LongLength} bytes, expected {n * 4}");
                        var f = new float[n];
                        Buffer.BlockCopy(b, 0, f, 0, b.Length);
                        long q = 0;
                        for (int il = 0; il < nil; il++)
                            for (int xl = 0; xl < nxl; xl++)
                                for (int k = 0; k < nk; k++) tr[map.ToGrid(il, xl, k)] = f[q++];
                        log($"trend property '{tr.Name}' written");
                    }
                t.Commit();
            }
        }

        static IEnumerable<Workflow> AllWorkflows()
        {
            var stack = new Stack<WorkflowCollection>(PetrelProject.Workflows.WorkflowCollections);
            foreach (var w in PetrelProject.Workflows.Workflows) yield return w;
            while (stack.Count > 0)
            {
                var c = stack.Pop();
                foreach (var w in c) yield return w;
                foreach (var cc in c.WorkflowCollections) stack.Push(cc);
            }
        }

        public static void RunWorkflow(Dictionary<string, object> job, Project project, Action<string> log)
        {
            string wfName = (string)job["workflow"];
            var wf = AllWorkflows().FirstOrDefault(w => w.Name == wfName)
                     ?? throw new InvalidOperationException("workflow not found: " + wfName +
                        " (available: " + string.Join(", ", AllWorkflows().Select(w => w.Name)) + ")");
            var grid = FindGrid(project, (string)job["grid"]) ?? throw new InvalidOperationException("grid not found");
            var map = DetectAxes(grid, log);
            string propName = (string)job["facies_property"];
            DictionaryProperty Fac() => grid.PropertyCollection.DictionaryProperties.First(p => p.Name == propName);
            log("workflow inputs: " + string.Join(", ", wf.InputReferenceVariables.Select(v => v.Name)));

            string outDir = (string)job["out_dir"];
            Directory.CreateDirectory(outDir);
            foreach (var s in (List<object>)job["seeds"])
            {
                int seed = Convert.ToInt32(s);
                var runner = new WorkflowRunner(wf);
                var refVar = wf.InputReferenceVariables.FirstOrDefault(v => v.Name.TrimStart('$') == "facies");
                if (refVar != null) runner.SetInputVariableBinding(refVar, Fac());
                bool bound = false;
                foreach (var name in new[] { "$seed", "seed" })
                {
                    try { runner.SetInputVariableBinding<double>(name, seed); bound = true; break; }
                    catch (Exception e) { log($"seed variable '{name}' not bound: {e.Message}"); }
                }
                if (!bound) log("WARNING: seed not bound - all realisations will be identical");
                runner.Run();
                var fac = Fac();
                int nil = map.N[0], nxl = map.N[1], nk = map.N[2];
                var buf = new byte[(long)nil * nxl * nk];
                long q = 0;
                for (int il = 0; il < nil; il++)
                    for (int xl = 0; xl < nxl; xl++)
                        for (int k = 0; k < nk; k++)
                        {
                            int v = fac[map.ToGrid(il, xl, k)];
                            buf[q++] = (byte)(DictionaryProperty.IsUndefinedValue(v) ? 255 : v);
                        }
                var f = Path.Combine(outDir, $"objects_seed{seed}.u8");
                File.WriteAllBytes(f, buf);
                log($"realisation seed={seed} -> {f}");
            }
        }
    }
}
