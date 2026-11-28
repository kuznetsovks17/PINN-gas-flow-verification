"""Replot the approved JIIP A/B targets, histories and all ten controls.

No training or forward integration is performed. With --prepare, copy the
minimum plotting data from the supplied study. Without it, render using only
the data shipped beside this script. All exports use the saved metric meanings.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator, FuncFormatter
import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator

ROOT = Path(__file__).resolve().parents[1]
SEEDS = tuple(range(150001, 160001, 1000))
STEPS = (0, 25, 50, 100, 200, 350, 500)
LENGTH = 1.3765753615509804
ELL_L, ELL_R = 2.402943130437406e-8, 6.770713038532898e-8
INK, BLUE, RUST = "#20272b", "#185adb", "#a34c24"
COLORS = ["#205B87", "#C96B2C", "#2A7D56", "#9167A2", "#AB4151",
          "#418D9F", "#807B24", "#6E5146", "#CC6C98", "#545E6B"]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9.5,
        "axes.titlesize": 10, "axes.labelsize": 9.5,
        "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 9,
        "mathtext.fontset": "dejavusans", "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.spines.right": False, "axes.spines.top": False,
        "axes.linewidth": .65, "axes.edgecolor": "#657079",
        "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": INK, "ytick.color": INK,
        "axes.axisbelow": True, "grid.color": "#cfd5d9", "grid.linewidth": .45,
        "grid.alpha": .65, "legend.frameon": False,
        "xtick.major.size": 3, "ytick.major.size": 3,
        "axes.formatter.useoffset": False,
        "legend.handlelength": 2.0, "legend.handletextpad": .5,
    })


def save(fig, name, output):
    out = output / "figures"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight", pad_inches=.035,
                metadata={"CreationDate": None, "Title": name.replace("_", " ")})
    fig.savefig(out / f"{name}.png", dpi=400, bbox_inches="tight", pad_inches=.035)
    plt.close(fig)


def prepare(workspace, data):
    package = workspace / "review_inputs/JIIP_reproducibility"
    data.mkdir(parents=True, exist_ok=True)
    manifest = {"operation": "Replot existing results; no new numerical experiment",
                "cases": {"A": "A_original", "B": "analytic-B, warming=0.005"},
                "seeds": SEEDS, "sources": []}
    for case in "AB":
        for control in ("u0", "uR"):
            source = workspace / f"revision_work/controls/control_{case}_{control}_pointwise.csv"
            shutil.copy2(source, data / source.name)
            manifest["sources"].append({"path": str(source.relative_to(workspace)), "sha256": digest(source)})
    for name in ("per_run.csv", "convergence_history.csv"):
        source = package / "supplement/study" / name
        df = pd.read_csv(source)
        df = df[df.group.isin(["A", "B"])].copy()
        df.to_csv(data / name, index=False)
        manifest["sources"].append({"path": str(source.relative_to(workspace)), "sha256": digest(source),
                                    "selection": "Principal A/B only"})
    source = package / "archived-study/experiments/case_a/a_reference_1344_800.npz"
    expected = "fb51f65677eaf7af71fd52b4cd29ab104bc5ab16b2c239fb8e0934bd0ad4601a"
    assert digest(source) == expected, "Case A generating target differs from archived provenance"
    with np.load(source, allow_pickle=False) as a:
        np.savez_compressed(data / "target_A_plot_source.npz", x=a["x"], t=a["t"], temperature_K=343*a["q"][:, :, 2])
    manifest["sources"].append({"path": str(source.relative_to(workspace)), "sha256": expected,
                                "selection": "Temperature component at all original nodes and all 41 saved times"})
    source = package / "analytic-B/code/target_profile.py"
    shutil.copy2(source, data / "target_B_definition.py")
    manifest["sources"].append({"path": str(source.relative_to(workspace)), "sha256": digest(source)})
    (data / "editorial_plot_provenance.json").write_text(json.dumps(manifest, indent=2)+"\n")


def target_functions(data):
    with np.load(data / "target_A_plot_source.npz", allow_pickle=False) as a:
        x, t, temperature = a["x"], a["t"], a["temperature_K"]
    interpolator = RegularGridInterpolator((t, x), temperature, bounds_error=True)
    def a(x, t):
        return interpolator(np.stack(np.broadcast_arrays(t, x), axis=-1))
    def b(x, t):
        x, t = np.broadcast_arrays(x, t)
        g = x**3 * (10 + x*(-15 + 6*x))
        r = (t + .05*np.expm1(-t/.05)) / (1 + .05*np.expm1(-1/.05))
        return 343*(1 - .025*(g+r) + .005*np.sin(np.pi*x)**2*np.sin(np.pi*t)**2)
    return x, t, (a, b)


def targets(data, output):
    # Author-selected spatial profiles only, using Figure 4's typography,
    # palette, grid and spine conventions.
    import importlib.util
    source = Path(__file__).with_name("plot_state_profiles.py")
    spec = importlib.util.spec_from_file_location("jiip_profile_style", source)
    profile = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(profile)
    x, _, functions = target_functions(data)
    with plt.rc_context():
        profile.style()
        fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.75))
        fig.subplots_adjust(left=.105, right=.987, top=.78, bottom=.24,
                            wspace=.29)
        colors = profile.COLORS
        styles = ["-", (0, (4.2, 2.2)), "-."]
        selected = (.25, .5, .75)
        for col, (function, case) in enumerate(zip(functions, "AB")):
            sp = axes[col]
            for value, color, line in zip(selected, colors, styles):
                sp.plot(x, function(x, value), color=color, ls=line, lw=1.6)
            sp.set_xlim(-.02, 1.02); sp.set_xticks([0, .5, 1])
            sp.set_ylim(325, 345); sp.set_yticks([325, 330, 335, 340, 345])
            sp.grid(True)
            sp.set_title(f"({chr(97 + col)}) Case {case}", loc="left")
            if col == 0:
                sp.set_ylabel(r"Temperature $T_d$ (K)", color=profile.COLORS[2])
            sp.set_xlabel(r"Normalized position $x$")
        handles = [Line2D([], [], color=color, lw=1.6, ls=line)
                   for color, line in zip(colors, styles)]
        fig.legend(handles, [fr"$\tau={value:g}$" for value in selected],
                   loc="upper center", bbox_to_anchor=(.55, 1.005), ncols=3,
                   handlelength=2.3, columnspacing=2.0)
        save(fig, "desired_temperatures", output)


def control_data(case, control, data):
    df=pd.read_csv(data / f"control_{case}_{control}_pointwise.csv")
    values=df[[f"seed_{s}_m_per_s" for s in SEEDS]].to_numpy()
    np.testing.assert_allclose(values.mean(axis=1),df.mean_m_per_s,rtol=1e-14,atol=1e-12)
    np.testing.assert_allclose(values.std(axis=1,ddof=1),df.sample_sd_m_per_s,rtol=1e-11,atol=1e-12)
    return df,values


def control_legend(fig):
    handles=[Line2D([],[],color=c,lw=1.3,label=str(s)) for c,s in zip(COLORS,SEEDS)]
    fig.legend(handles=handles,loc="lower center",bbox_to_anchor=(.5,.013),ncols=5,
               title="Initialization seed (same colours in all control panels)",fontsize=8.8,
               title_fontsize=9.1,columnspacing=1.3,handlelength=1.65)
    fig.legend(handles=[Line2D([],[],color=INK,lw=1.6,ls="--",label="Mean of ten"),
                        Patch(facecolor="#cfd3d6",alpha=.65,label=r"Mean $\pm$ pointwise sample SD")],
               loc="lower center",bbox_to_anchor=(.5,.145),ncols=2,fontsize=9)


def draw_controls(ax,df,values,coordinates,mask):
    order=np.argsort(coordinates[mask]); xx=coordinates[mask][order]
    mu=df.mean_m_per_s.to_numpy()[mask][order]; sd=df.sample_sd_m_per_s.to_numpy()[mask][order]
    ax.fill_between(xx,mu-sd,mu+sd,color="#cfd3d6",alpha=.65,zorder=1)
    for j,c in enumerate(COLORS):
        ax.plot(xx,values[mask,j][order],color=c,lw=1.0,alpha=.9,zorder=2)
    ax.plot(xx,mu,color=INK,lw=1.75,ls="--",zorder=3)
    ax.set_ylabel("Velocity (m s$^{-1}$)")
    ax.grid(axis="both");ax.yaxis.set_major_locator(MaxNLocator(5))


def controls(data, output):
    fig,axes=plt.subplots(2,2,figsize=(7.1,5.9))
    fig.subplots_adjust(left=.11,right=.985,bottom=.29,top=.94,wspace=.29,hspace=.53)
    for row,case in enumerate("AB"):
        for col,control in enumerate(("u0","uR")):
            df,values=control_data(case,control,data);xx=df.coordinate.to_numpy()
            ax=axes[row,col]
            draw_controls(ax,df,values,xx,np.ones(len(xx),bool))
            ax.set_title(f"({chr(97+row*2+col)})  Case {case}: "+("initial velocity" if col==0 else "right-boundary velocity"),loc="left")
            ax.set_xlabel("Position $x$" if col==0 else r"Time $\tau$")
            ax.set_xlim((-.02,1.02) if col==0 else (0,1))
            ax.set_xticks([0,.25,.5,.75,1])
    control_legend(fig);save(fig,"recovered_controls",output)
    fig,axes=plt.subplots(2,2,figsize=(7.1,5.9))
    fig.subplots_adjust(left=.11,right=.985,bottom=.29,top=.94,wspace=.29,hspace=.53)
    for row,case in enumerate("AB"):
        df,values=control_data(case,"u0",data);x=df.coordinate.to_numpy()
        for col,ell in enumerate((ELL_L,ELL_R)):
            dist=x if col==0 else 1-x
            mask=(dist>=0)&(dist<=8*ell*(1+1e-8))
            ax=axes[row,col]
            draw_controls(ax,df,values,dist*LENGTH*1e6,mask)
            core_width=8*ell*LENGTH*1e6
            ax.set_xlim(-.02*core_width,1.02*core_width)
            ax.set_xlabel("Distance from "+("left" if col==0 else "right")+r" boundary ($\mu$m)")
            ax.set_title(f"({chr(97+row*2+col)})  Case {case}: "+("left" if col==0 else "right")+" boundary core",loc="left")
            ax.xaxis.set_major_locator(MaxNLocator(4))
    control_legend(fig);save(fig,"initial_controls_wall_cores",output)


def tracking(data, output):
    history=pd.read_csv(data/"convergence_history.csv")
    outcome=pd.read_csv(data/"per_run.csv")
    fig,axes=plt.subplots(2,2,figsize=(7.1,5.5))
    fig.subplots_adjust(left=.105,right=.98,bottom=.16,top=.94,wspace=.28,hspace=.70)
    for col,case in enumerate("AB"):
        ax=axes[0,col]
        table=history[history.group==case].pivot(index="seed",columns="iteration",values="RMS_K").reindex(index=SEEDS,columns=STEPS)
        assert table.notna().all().all() and table.shape==(10,7)
        values=table.to_numpy()
        for series in values:ax.plot(STEPS,series,color=BLUE,lw=.8,alpha=.33)
        ax.plot(STEPS,values.mean(axis=0),color=BLUE,lw=1.8,marker="o",ms=3)
        ax.set_yscale("log");ax.set_ylim(.45,8)
        ax.set_yticks([.5,1,2,4,8]);ax.yaxis.set_major_formatter(FuncFormatter(lambda v,p:f"{v:g}"))
        ax.set_xlim(-8,508);ax.set_xticks([0,100,200,350,500])
        ax.set_title(f"({chr(97+col)})  Case {case}: training",loc="left")
        ax.set_xlabel("L-BFGS-B iteration");ax.set_ylabel("Tracking RMS (K)");ax.grid(axis="y")
        ax=axes[1,col]
        df=outcome[outcome.group==case].set_index("seed").loc[list(SEEDS)]
        offsets=np.linspace(-.095,.095,10)
        for k,(name,c,marker) in enumerate(zip(["neural_tracking_K","FEM_tracking_K"],[BLUE,RUST],["o","s"])):
            v=df[name].to_numpy()
            ax.scatter(k+offsets,v,color=c,s=20,alpha=.8,marker=marker,zorder=3,linewidths=.4,edgecolors="white")
            ax.errorbar(k+.19,v.mean(),yerr=v.std(ddof=1),color=INK,fmt="_",capsize=3,lw=1.25,ms=9,zorder=4)
        ax.set_title(f"({chr(99+col)})  Case {case}: final tracking",loc="left")
        ax.set_xticks([0,1],["PINN","FEM replay"]);ax.set_xlim(-.33,1.45)
        ax.set_ylabel("Tracking RMS (K)");ax.grid(axis="y")
        ax.yaxis.set_major_locator(MaxNLocator(5))
    fig.legend(handles=[Line2D([],[],color=BLUE,lw=.8,alpha=.4,label="Individual run (training)"),
                        Line2D([],[],color=BLUE,lw=1.8,marker="o",ms=3,label="Mean of ten (training)"),
                        Line2D([],[],color=INK,lw=1.3,marker="_",label=r"Mean $\pm$ sample SD (final)")],
               loc="lower center",bbox_to_anchor=(.5,.02),ncols=2,fontsize=8.8)
    save(fig,"training_and_tracking",output)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prepare",type=Path,
                   help="Explicit original workspace containing review_inputs/ and revision_work/; extracted plotting inputs are written under OUTPUT/data")
    p.add_argument("--output",type=Path,default=ROOT.parent/"build",
                   help="Render root; figures go to OUTPUT/figures (default: repository build/)")
    args=p.parse_args()
    output=args.output.resolve()
    data=ROOT/"data"
    if args.prepare:
        data=output/"data"
        prepare(args.prepare.resolve(),data)
    style();targets(data,output);controls(data,output);tracking(data,output)
    outputs={p.name:digest(p) for p in sorted((output/"figures").glob("*.pdf")) if p.stem in
             ("desired_temperatures","recovered_controls","initial_controls_wall_cores","training_and_tracking")}
    review=output/"review";review.mkdir(parents=True,exist_ok=True)
    (review/"editorial_figure_hashes.json").write_text(json.dumps(outputs,indent=2)+"\n")
    print(json.dumps({"rendered":list(outputs),"new_training_or_FEM_runs":0},indent=2))


if __name__=="__main__":main()
