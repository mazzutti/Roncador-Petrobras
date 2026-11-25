// Ocean plug-in wrapper so that Petrel loads RoncadorBridge.dll at startup.
// Petrel's "-exec <type> <method>" only searches assemblies that are already loaded
// (Core.PetrelM: ClrMainFrame.executeSilentTask -> AppDomain.GetAssemblies), so the bridge
// must be registered as a plug-in (PluginManagerSettings.xml, StartMode=Startup).

using System;
using System.Collections.Generic;
using Slb.Ocean.Core;

namespace RoncadorBridge
{
    public class Plugin : Slb.Ocean.Core.Plugin
    {
        public override string AppVersion => "2023.1";
        public override string Author => "Roncador FaciesGAN export";
        public override string Contact => "mazzutti@users.noreply.github.com";
        public override IEnumerable<PluginIdentifier> Dependencies => null;
        public override string Description => "Loads generated FaciesGAN cubes into Petrel (executed via -exec).";
        public override string ImageResourceName => null;
        public override Uri PluginUri => new Uri("https://github.com/mazzutti/FaciesGAN-Pytorch");
        public override IEnumerable<ModuleReference> Modules
        {
            get { yield return new ModuleReference(typeof(Module)); }
        }
        public override string Name => "Roncador FaciesGAN Bridge";
        public override PluginIdentifier PluginId =>
            new PluginIdentifier(typeof(Plugin).FullName, typeof(Plugin).Assembly.GetName().Version);
        public override ModuleTrust Trust => new ModuleTrust("Default");
    }

    public class Module : IModule
    {
        public void Initialize() { }
        public void Integrate() { }
        public void IntegratePresentation() { }
        public void Disintegrate() { }
        public void Dispose() { }
    }
}
