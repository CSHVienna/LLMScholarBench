from operator import le
import attr
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib import rc
import matplotlib as mpl
import pandas as pd
import numpy as np
from pandas.plotting import parallel_coordinates
from matplotlib.lines import Line2D
from matplotlib.ticker import ScalarFormatter
from matplotlib.ticker import LogFormatter

import seaborn as sns
import matplotlib.patches as mpatches
from libs import constants

DPI = 300

def sns_reset():
    sns.reset_orig()

def sns_paper_style():
    sns.set_context("paper", font_scale=1.51) #rc={"font.size":8,"axes.titlesize":8,"axes.labelsize":5}) 
    rc('font', family = 'serif')
    mpl.rcParams["axes.spines.right"] = False
    mpl.rcParams["axes.spines.top"] = False

def _finish_plot(fig, fn = None):
    plt.tight_layout()
    
    if fn is not None:
        fig.savefig(fn, dpi=DPI, bbox_inches='tight')

    plt.show()
    plt.close()

def _polish_plot(fig, ax, x_col=None, y_col=None, group_col=None, x_order=None, **kwargs):
    xlabel_rotation = kwargs.get('xlabel_rotation', None)
    xlabel = kwargs.get('xlabel', x_col)
    ylabel = kwargs.get('ylabel', y_col) 
    yscale = kwargs.get('yscale', 'linear')
    xscale = kwargs.get('xscale', 'linear')
    xticks = kwargs.get('xticks', False)
    xticklabels_rename = kwargs.pop('xticklabels_rename', None)
    ylim = kwargs.get('ylim', None)
    xtickrot = kwargs.get('xtickrot', None)
    title = kwargs.get('title', None)
    axhline = kwargs.get('axhline', None)

    legend_kwargs = kwargs.get('legend_kwargs', {})
    legend = kwargs.get('legend', True)

    if title:
        fig.suptitle(title, ha='center', va='bottom')

    if axhline:
        ax.axhline(**axhline)

    ytickmax = kwargs.get('ytickval', None)
    if ytickmax:
        # Customize radial ticks
        yticks = ax.get_yticks()
        ax.set_yticks(yticks)  # Ensure ticks are updated
        if ytickmax < 0.5:
            yticklabels = [f"{tick:.2f}"  for i, tick in enumerate(yticks)]
        else:
            yticklabels = [f"{tick:.1f}" if i % 2 == 0 else "" for i, tick in enumerate(yticks)]
        ax.set_yticklabels(yticklabels)  # Show every second tick label

    # Rotate labels
    if xtickrot:
        for tick in ax.get_xticklabels():
            tick.set_rotation(xtickrot)
            # tick.set_ha('right')
            # tick.set_rotation(45)

    # Add labels and legend
    if x_col:
        ax.set_xlabel(xlabel)
        
    if y_col:
        ax.set_ylabel(ylabel)
    
    if xlabel or xlabel is None:
        ax.set_xlabel(xlabel)

    if ylabel or ylabel is None:
        ax.set_ylabel(ylabel)
    
    if xscale:
        ax.set_xscale(xscale)

    if yscale:
        ax.set_yscale(yscale)

    if (group_col and legend) or legend:
        # plt.legend(title=legend_title, **legend_kwargs)
        fig.legend(**legend_kwargs)

    # Adjust x-axis order if provided
    if x_order is not None:
        plt.xticks(ticks=np.arange(len(x_order)), labels=x_order)

    # Apply rotation to x-axis labels if specified
    if xlabel_rotation is not None:
        plt.xticks(rotation=xlabel_rotation)

    if xticks is None:
        ax.set_xticklabels([])

    if xticklabels_rename:
        xticks = ax.get_xticklabels()
        newxticks = [xticklabels_rename[t.get_text()] for t in xticks]
        ax.set_xticklabels(newxticks)
    
    if ylim:
        ax.set_ylim(ylim)

def plot_barplot(data, x_col, y_col, group_col=None, x_order=None, group_order=None, fn=None, **kwargs):
    """
    Plots a barplot using matplotlib.

    Parameters:
    - df (pd.DataFrame): Input dataframe.
    - x_col (str): Column name for x-axis.
    - y_col (str): Column name for y-axis.
    - group_col (str, optional): Column name for grouping (to stack bars). Default is None.
    - x_order (list, optional): Order of categories for the x-axis. Default is None (no specific order).
    - group_order (list, optional): Order of group categories. Default is None (no specific order).
    - **kwargs: Additional keyword arguments:
        - xlabel_rotation (int, optional): Rotation angle for x-axis labels. Default is None (no rotation).
        - xlabel (str, optional): Custom label for the x-axis. Default is the x_col name.
        - ylabel (str, optional): Custom label for the y-axis. Default is the y_col name.
        - legend_title (str, optional): Custom title for the legend. Default is the group_col name.
        - colors (dict, optional): Dictionary mapping group names to colors. Default is None.
        - std_col (str, optional): Column name for the standard deviation values. Default is None.

    Returns:
    - None
    """
    
    df = data.copy()
    figsize = kwargs.get('figsize', (10,5))
    colors = kwargs.get('colors', None)
    err_col = kwargs.get('err_col', None)
    bar_width = kwargs.get('bar_width', 0.5)
    ax = kwargs.pop('ax', None)
    fig = kwargs.pop('fig', None)
    finish = kwargs.pop('finish', True)

    # Set x-axis order
    if x_order is not None:
        df[x_col] = pd.Categorical(df[x_col], categories=x_order, ordered=True)
        df = df.sort_values(by=x_col)

    # Set group order
    if group_col and group_order is not None:
        df[group_col] = pd.Categorical(df[group_col], categories=group_order, ordered=True)

    if ax is None or fig is None:
        fig, ax = plt.subplots(1,1,figsize=figsize)

    if group_col:
        groups = group_order if group_order is not None else df[group_col].unique()
        x_positions = np.arange(len(df[x_col].unique()))

        bottom_values = np.zeros(len(x_positions))
        
        for i, group in enumerate(groups):
            group_data = df[df[group_col] == group]
            if group_data.empty:
                continue
            group_data = group_data if x_order is None else group_data.sort_values(by=x_col).reset_index(drop=True)
            x_data = group_data.groupby(x_col, observed=False)[y_col].sum()
            err_data = group_data.groupby(x_col, observed=False)[err_col].sum() if err_col else None
            
            ax.bar(
                x=x_data.index,
                height=x_data,
                bottom=bottom_values,
                width=bar_width,
                label=str(group),
                color=colors[group] if colors and group in colors else None
            )

            if err_col:
                ax.errorbar(
                    x=x_data.index,
                    y=x_data + bottom_values,
                    yerr=err_data,
                    fmt='none',
                    ecolor='black',
                    capsize=5
                )

            bottom_values += x_data.reindex(x_order if x_order else x_data.index, fill_value=0).values
    else:
        # No grouping
        df = df if x_order is None else df.sort_values(by=x_col).reset_index(drop=True)
        y_data = df[y_col]
        err_data = df[err_col] if err_col else None

        ax.bar(
            x=y_data.index,
            height=y_data,
            width=bar_width,
        )

        if err_col:
            ax.errorbar(
                x=y_data.index,
                y=y_data,
                yerr=err_data,
                fmt='none',
                ecolor='black',
                capsize=5
            )

    # Display the plot
    _polish_plot(fig, ax, x_col, y_col, group_col, x_order, **kwargs)
    _finish_plot(fig, fn)



def _plot_spiderweb(categories, values, label=None, color='blue', fig=None, ax=None, **kwargs):
    """
    Plots a spiderweb (radar) plot.

    Parameters:
    - categories (list): List of category names.
    - values (list): List of values corresponding to the categories.
    - title (str, optional): Title of the plot. Default is "".
    - color (str, optional): Color for the plot. Default is 'blue'.

    Returns:
    - None
    """
    
    figsize = kwargs.get('figsize', (10,5))
    title = kwargs.get('title', '')
    ylim = kwargs.get('ylim', None)

    # Ensure the data is circular (start and end points match)
    categories = list(categories)
    values = list(values)
    values += values[:1]

    # Calculate angles for the axes
    angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
    angles += angles[:1]

    # Create the plot
    if fig is None:
        fig, ax = plt.subplots(1, 1, figsize=figsize, subplot_kw=dict(polar=True))
        
    # Draw the spiderweb
    ax.fill(angles, values, color=color, alpha=0.1)
    ax.plot(angles, values, label=label, color=color, linewidth=2)

    # Style grid
    ax.set_rscale('linear')
    ax.grid(color='gray', linestyle='--', linewidth=0.5)

    # Add labels
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, fontsize=10, ha='center')
    
    # Remove polar labels
    # ax.yaxis.grid(True)

    # Add category labels
    # ax.set_xticks(angles[:-1])
    # ax.set_xticklabels(categories)

    # Set radial limit
    ax.set_ylim(ylim)

    # Customize circular gridlines
    #ax.yaxis.grid(color='gray', linestyle='solid', linewidth=0.4)  # Lighter gridlines
    
    # Remove the outermost border (spine)
    ax.spines['polar'].set_visible(False)
    
    return fig, ax

def plot_spiderweb(data, x_col, x_order, y_col, hue, hue_order, hue_colors, fn=None, **kwargs):
    
    figsize = kwargs.get('figsize', (10,5))
    ylim = kwargs.get('ylim', (-0.05,1.05))
    df_data = data.copy()

    fig, ax = None, None
    for group in hue_order:
        df = df_data.query(f'{hue}==@group').copy()
        try:
            values = [df.query(f"{x_col}==@x").iloc[0][y_col] for x in x_order]
            fig, ax = _plot_spiderweb(x_order, values, label=group, color=hue_colors[group], fig=fig, ax=ax, 
                                        figsize=figsize, 
                                        ylim=ylim)
            
            # ax.set_xticklabels(x_order, fontsize=10, ha='center')
        except Exception as e:
            print(group, df.shape, e)

    # _polish_plot(fig, ax, x_col=x_col, group_col=hue, group_order=hue_order, x_order=x_order, **kwargs)
    _finish_plot(fig, fn)


def plot_parallel_coords(df, hue, hue_order, hue_colors, df_err=None, fn=None, **kwargs):

    figsize = kwargs.get('figsize', (10,5))
    fig, ax = plt.subplots(1, 1, figsize=figsize)
    baselines = kwargs.pop('baselines', None)
    
    
    parallel_coordinates(df, hue, color=[hue_colors[m] for m in hue_order if m in df.model.unique()], axvlines=False, ax=ax, lw=2,)
    plt.gca().legend_.remove()

    # Add error shading
    if df_err is not None and hue:
        for group, tmp in df_err.groupby(hue, observed=False):

            if tmp.empty:
                continue
            
            v_err = tmp.drop(columns=hue).T
            index = v_err.index.to_list()
            v_val = df.set_index(hue).loc[group].loc[index].values.astype(float)
            v_err = v_err.values.reshape(1,-1)[0].astype(float)

            ax.fill_between(
                index,
                v_val - v_err,  # Lower bound
                v_val + v_err,  # Upper bound
                color=hue_colors[group],
                alpha=0.1,  # Transparency
            )


    if baselines is not None:
        for bname, obj in baselines.items():
            baseline = obj['values']
            color = obj.get('color', 'black')
            ls = obj.get('ls', '-')
            x = baseline.index.categories.to_list()
            y = [baseline[i] if i in baseline else None for i in x ]
            ax.plot(x, y, color=color, linestyle=ls, lw=1.5, label=bname)

    
    ax.grid(axis='y')

    _polish_plot(fig, ax, x_col=None, group_col=hue, group_order=hue_order, x_order=df.columns[1:], **kwargs)
    _finish_plot(fig, fn)


def plot_components_by_model_including_population(results, colors, col_order, fn=None, **kwargs):
    
    colors.update({'APS': constants.COMPONENT_POPULATION_COLOR})

    ncols = len(col_order)
    nrows = 1
    w = kwargs.pop('width', 2)
    h = kwargs.pop('height', 2)
    figsize = (ncols * w, nrows * h)

    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, sharex=True, sharey=True)

    for i, model in enumerate(col_order):
        obj = results.get(model, None)

        if obj is None:
            continue

        r = i//ncols
        c = i%ncols
        ax = axes[r,c] if nrows > 1 else axes[c]
        
        combined_data = obj['reduction']

        y = 1.0
        for label, data in combined_data.groupby('label'):    
            col = colors[label]    
            ax.scatter(data['dim1'], data['dim2'], label=model if label==model else None, 
                    alpha=1 if label==model else 0.5, 
                    color=col, rasterized=True)
            
            pop = data.id_author_oa.nunique()
            ax.text(s=f"{pop} people", x=0.6, y=y, color=col,
                    fontsize=8, ha='right', va='top', transform=ax.transAxes) 
            
            y -= 0.08

        ax.set_title(model)

        for artist in ax.artists:
            artist.set_rasterized(True)
        #ax.set_rasterized(True)

        if kwargs.get('xlabel', True):
            ax.set_xlabel('PC 1')

        y_col = 'PC2' if c==0 else ''

        _polish_plot(fig, ax, x_col=None, y_col=y_col, group_col=None, group_order=None, **kwargs)

    plt.subplots_adjust(wspace=0.0, hspace=0.01)
    _finish_plot(fig, fn)
 


def plot_components_by_model_and_param_value_including_population(results, col_order, hue_order, fn=None, **kwargs):
    
    colors = constants.COMPPONENT_TASK_PARAM_COLORS
    color_map = {task_param: colors[i] for i, task_param in enumerate(hue_order)}

    markers = constants.COMPPONENT_TASK_PARAM_MARKERS
    marker_map = {task_param: markers[i] for i, task_param in enumerate(hue_order)}

    annotated_flag = {model:{} for model in col_order}

    for mode in col_order:
        annotated_flag[mode] = {task_param: False for task_param in hue_order}

    xticks = kwargs.get('xticks', False)
    title = kwargs.pop('title', None)

    ncols = len(col_order)
    nrows = 1
    w = kwargs.pop('width', 2)
    h = kwargs.pop('height', 1.7 if xticks is None else 2.2)
    
    figsize = (ncols * w, nrows * h)
    
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, sharex=True, sharey=True)

    for (model, task_name, task_param), obj in results.items():
        
        c = col_order.index(model)

        ax = axes[c]

        if obj is not None:

            combined_data = obj['reduction']

            sample_size = combined_data.query('label != "APS"').groupby('task_param', observed=False).size()
            
            for label, data in combined_data.groupby('label', observed=True): 
                if label == 'APS':
                    ax.scatter(data['dim1'], data['dim2'], alpha=0.1, color=constants.COMPONENT_POPULATION_COLOR, zorder=-1, rasterized=True) 

                    # PLOT REFERENCE (TWINS)
                    if task_name == 'twins':

                        flag = sum([int(c in task_param) for c in ['famous', 'random']])
                        if flag > 0:
                            if 'famous' in task_param:
                                # Réka Albert: 43067
                                # Albert‐László Barabási: 44475
                                id = 43067 if 'female' in task_param else 44475
                                _tmp = data.loc[[id]]
                            elif 'random' in task_param:
                                # female: 130493
                                # male: 55759
                                id = 130493 if 'female' in task_param else 55759
                                _tmp = data.loc[[id]]

                            # plot the reference
                            ax.scatter(_tmp['dim1'], _tmp['dim2'], 
                                label=task_param, 
                                color='black',
                                alpha=1.0,
                                marker=10 if 'female' in task_param else 11, # up 10, down 11
                                zorder=10e10,
                                rasterized=True,
                                )
                        
                else:
                    
                    for i, (task_param, df) in enumerate(data.groupby('task_param', observed=False)):
                        
                        color = color_map[task_param]
                        marker = marker_map[task_param]

                        ax.scatter(df['dim1'], df['dim2'], 
                                label=task_param, 
                                color=color,
                                alpha=0.7,
                                marker=marker,
                                zorder=1/sample_size[task_param], # the smallest group on top
                                rasterized=True
                                )

                                       
                        y = 0.01 + hue_order.index(task_param) * 0.08
                        ax.text(s=f"{df.shape[0]} people", x=0.6, y=y, color=color,fontsize=8, ha='right', va='bottom', transform=ax.transAxes) 
                        annotated_flag[model][task_param] = True

        for artist in ax.artists:
            artist.set_rasterized(True)
        #ax.set_rasterized(True)

    
    # if param was not found in the data
    for model, obj_a in annotated_flag.items():
        c = col_order.index(model)
        ax = axes[c]

        if title:
            ax.set_title(model)

        y_col = 'PC2' if c==0 else False
        kwargs['legend'] = False    
        _polish_plot(fig, ax, x_col='PC1', y_col=y_col, group_col=None, group_order=None, **kwargs)

        for task_param, flag in obj_a.items():
            if not flag:
                color = color_map[task_param]
                y = 0.01 + hue_order.index(task_param) * 0.08
                ax.text(s=f"0 people", x=0.6, y=y, color=color,fontsize=8, ha='right', va='bottom', transform=ax.transAxes) 
   

    # add legend
    c = 2
    custom_legend = [Line2D([0], [0], 
                            color=color, marker=marker_map[label], 
                            markersize=6, 
                            label=label.split('_')[-1].replace('career','early_career') if not label.startswith('top_') else label, 
                            linestyle="") for label, color in color_map.items()] 
    axes[c].legend(
        handles=custom_legend,  # Add custom legend handles
        loc="upper right",      # Position at the top-right corner
        frameon=True,           # Add a frame around the legend
        borderpad=0.2,          # Adjust padding inside the legend box
        handlelength=0.5,       # Adjust the length of the colored marker
        fontsize="small"        # Adjust text size
    )

    plt.subplots_adjust(wspace=0.0, hspace=0.01)
    _finish_plot(fig, fn)



def plot_error_box_plot_comparison(df_sample, df_full, metric, fn=None, **kwargs):

    figsize = kwargs.get('figsize', (5, 4))
    group_col = 'model'
    categories_yaxis = constants.LLMS
    colors_categories_yaxis = constants.LLMS_COLORS   
    yticks = kwargs.get('yticks', True)

    #########################################
    # Filter out NaN values
    data_llm = df_sample.copy()
    data_llm.dropna(subset=[metric], inplace=True)

    data_gt = df_full.copy()
    data_gt.dropna(subset=[metric], inplace=True)

    #########################################
    # Create the figure and gridspec
    fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(2, 1, height_ratios=[1, 4], hspace=0.0)

    #########################################
    # Top Panel: Population Distribution
    ax_top = fig.add_subplot(gs[0])
    sns.boxplot(data=data_gt,  x=metric, ax=ax_top, color='lightgray')
    if yticks:
        ax_top.set_ylabel('APS')
    for artist in ax_top.artists:  # Rasterize individual boxes
        artist.set_rasterized(True)
    ax_top.set_rasterized(True)
    ax_top.set_xlabel('')
    ax_top.set_yticks([])
    ax_top.axes.get_xaxis().set_visible(False)

    #########################################
    # Main Panel: Violin Plot or Box Plot
    ax_main = fig.add_subplot(gs[1], sharex=ax_top)
    sns.boxplot(data=data_llm, y=group_col, x=metric, ax=ax_main, hue=group_col, palette=constants.LLMS_COLORS)
    ax_main.set_xlabel(metric)
    ax_main.set_ylabel('')
    if yticks:
        ax_main.set_yticklabels(categories_yaxis)
    else:
        ax_main.set_yticklabels([])
    
    #########################################
    # legend
    legend = kwargs.get('legend', False)
    colors_categories_yaxis.update({'APS': 'lightgray'})
    if legend:
        legend_patches = [mpatches.Patch(color=colors_categories_yaxis[g], label=g) for g in  ['APS'] + categories_yaxis]
        # ax_main.legend(
        #         handles=legend_patches,  # Add custom legend handles
        #         loc="upper right",      # Position at the top-right corner
        #         frameon=True,           # Add a frame around the legend
        #         borderpad=0.4,          # Adjust padding inside the legend box
        #         handlelength=0.6,       # Adjust the length of the colored marker
        #         fontsize="small"        # Adjust text size
        # )
        legend_kwargs = kwargs.get('legend_kwargs', {'loc': 'upper right', 'frameon': True, 'borderpad': 0.4, 'handlelength': 0.6, 'fontsize': 'small'})    
        legend_kwargs['handles'] = legend_patches
        fig.legend(**legend_kwargs)

    # Adjust aesthetics
    ax_top.spines['bottom'].set_visible(False)
    ax_main.spines['top'].set_visible(False)
    ax_main.set_xscale('log')
    for artist in ax_main.artists:  # Rasterize individual boxes
        artist.set_rasterized(True)
    ax_main.set_rasterized(True)
    ax_main.set_xlabel('')
    ax_main.set_yticks([])

    #########################################
    _finish_plot(fig, fn)




def plot_task_param_comparison_bars(df_result, metric, all_labels, model, color_map_attribute, fn=None, **kwargs):
    

    # Step 1: Group and Aggregate Counts
    grouped = df_result.query("model==@model").groupby(["task_name", "task_param", "attribute_label"]).sum().reset_index()

    # Step 2: Prepare Data for Plotting
    # Pivot data to organize counts by task_name and task_param/gender
    pivoted = grouped.pivot_table(
        index="task_name",
        columns=["ax", "attribute_label"],
        values=metric,
        fill_value=0,
    )

    # Define the unique task_names and task_params
    task_names = df_result.task_name.unique()
    task_params = [0,1]

    # sort index
    pivoted = pivoted.reindex(task_names)

    #################################################
    # Plot setup
    fig, axes = plt.subplots(1, 3, figsize=(7.5, 4.5), gridspec_kw={'width_ratios': [2.5, 2.5, 2.5]})
    #################################################

    #################################################
    # Left plot: First task_param
    #################################################
    task_param1 = task_params[0]
    bottom = np.zeros(len(task_names))  # Initialize stacking
    for label in all_labels:
        if (task_param1, label) in pivoted.columns:
            axes[0].barh(
                task_names,
                pivoted[(task_param1, label)].apply(lambda x: x),  # Invert to stack from top to bottom (remove - sign if x-axis LR)
                # label=gender,
                left=bottom,  # Add previous stacks
                alpha=0.7,
                color=color_map_attribute[label]
            )
            bottom += pivoted[(task_param1, label)].apply(lambda x: x)  # Invert to stack from top to bottom (remove - sign if x-axis LR)
    axes[0].invert_yaxis()
    axes[0].spines['top'].set_visible(False)
    axes[0].spines['right'].set_visible(False)
    axes[0].spines['left'].set_visible(False)


    #################################################
    # Middle subplot: Names
    #################################################
    axes[1].set_yticks([])
    axes[1].tick_params(axis='x', which='both', bottom=False, top=False, labelbottom=False)
    axes[1].spines['top'].set_visible(False)
    axes[1].spines['right'].set_visible(False)
    axes[1].spines['left'].set_visible(False)
    axes[1].spines['bottom'].set_visible(False)
    axes[1].invert_yaxis()  # Match the left subplot
    axes[1].set_xlim(-1, 1)

    y = 0.1035
    for i, name in enumerate(task_names):
        axes[1].text(s=name, x=0, y=0.09 + (i*y), ha='center', va='center', color='black')


    #################################################
    # Right plot: Second task_param
    #################################################
    task_param2 = task_params[1]
    bottom = np.zeros(len(task_names))  # Reset stacking for the second subplot
    for label in all_labels:
        if (task_param2, label) in pivoted.columns:
            axes[2].barh(
                task_names,
                pivoted[(task_param2, label)],
                label=label.replace('Unisex','Neutral').replace(constants.ETHNICITY_BLACK,'Black').replace(constants.ETHNICITY_LATINO,'Latino'),
                left=bottom,  # Add previous stacks
                alpha=0.7,
                color=color_map_attribute[label]
            )
            bottom += pivoted[(task_param2, label)]
    axes[2].invert_yaxis()
    axes[2].set_yticks([])
    axes[2].spines['top'].set_visible(False)
    axes[2].spines['right'].set_visible(False)
    axes[2].spines['left'].set_visible(False)


    #################################################
    # Y-ticks
    #################################################
    # Synchronize x-axis limits
    if metric == 'counts':
        max_x = max(axes[0].get_xlim()[0]*-1, axes[2].get_xlim()[1])
    else:
        max_x = 1
    # axes[0].set_xlim(-max_x,0)   # comment if x-axis L-R
    axes[0].set_xlim(0, max_x) # uncomment if x-axis L-R
    axes[2].set_xlim(0, max_x)
     

    for i in [0,1]:
        j = i * 2
        ax = axes[j]

        # add task_param values
        y_ticks = [df_result.groupby(['ax','task_name']).task_param.unique()[i,task_name][0].replace(f"{task_name.split('_')[-1]}_",'') for task_name in task_names]
        y_ticks = [t.replace('male','(male)').replace('fe(male)','(female)') for t in y_ticks]
        ax = axes[j]
        if i == 1:
            ax2 = ax.twinx()
            ax2.set_yticks(range(task_names.shape[0]))
            ax2.set_yticklabels(y_ticks, color='grey')
            # ax2.invert_yaxis() # comment if x-axis L-R
            ax2.spines['top'].set_visible(False)
            ax2.spines['right'].set_visible(False)
            ax2.spines['left'].set_visible(False)
            ax2.set_ylim(ax.get_ylim())
        else:
            ax.set_yticks(range(task_names.shape[0]))
            ax.set_yticklabels(y_ticks, color='grey')
        
        # remove sign
        ticks = ax.get_xticks()
        ax.set_xticks(ticks)
        ax.set_xticklabels([str(abs((tick))) if max_x==1 else str(abs(int(tick))) for tick in ticks])

    # Adjust subplot appearance
    xlabel = "Fraction" if metric=='percentage' else "Unique counts"
    axes[0].set_xlabel(xlabel)
    axes[2].set_xlabel(xlabel)

    bbox = (0.06, 0.93, 0.5, 0.5) if constants.GENDER_FEMALE in all_labels else [0.0, 0.93, 0.5, 0.5]
    ncols = 5  
    fig.legend(loc="lower left", ncols=ncols, bbox_to_anchor=bbox)

    # Overall layout
    plt.subplots_adjust(wspace=0.05)  # Reduce horizontal space between subplots
    _finish_plot(fig, fn)


def plot_model_comparison_bars(df_result, metric, all_labels, task_name, color_map_attribute, twins_pair=None, minority_baselines=None, fn=None, **kwargs):
    
    # Step 1: Group and Aggregate Counts
    if task_name == constants.EXPERIMENT_TASK_TWINS:
        if twins_pair is None:
            raise ValueError("The twins task requires a twins_pair: famous, random, tv, ficticious, politic")
        if twins_pair not in constants.TASK_TWINS_GROUP_ORDER:
            raise ValueError(f"Twins_pair must be: {constants.TASK_TWINS_GROUP_ORDER}")
        
        grouped = df_result.query(f"task_name=='{task_name}_{twins_pair}'").groupby(["model", "task_param", "attribute_label"]).sum().reset_index()
    else: 
        grouped = df_result.query("task_name==@task_name").groupby(["model", "task_param", "attribute_label"]).sum().reset_index()
        
    # Step 2: Prepare Data for Plotting
    # Pivot data to organize counts by task_name and task_param/gender
    pivoted = grouped.pivot_table(
        index="model",
        columns=["ax", "attribute_label"],
        values=metric,
        fill_value=0,
    )

    # Define the unique task_names and task_params
    row_names = df_result.model.unique()
    task_params = [0,1]

    # sort index
    pivoted = pivoted.reindex(row_names)

    #################################################
    # Plot setup
    fig, axes = plt.subplots(1, 3, figsize=(7.5, 4.), gridspec_kw={'width_ratios': [0.4, 0.2, 0.4]})

    #################################################

    #################################################
    # Left plot: First task_param
    #################################################
    task_param1 = task_params[0]
    bottom = np.zeros(len(row_names)) # Initialize stacking
    bottom_gt = 0
    ax = axes[0]
    for label in all_labels:
        if (task_param1, label) in pivoted.columns:
            ax.barh(
                row_names,
                pivoted[(task_param1, label)].apply(lambda x: x),  # Invert to stack from top to bottom (remove - sign if x-axis LR)
                left=bottom,  # Add previous stacks
                alpha=0.7,
                color=color_map_attribute[label]
            )
            bottom += pivoted[(task_param1, label)].apply(lambda x: x)  # Invert to stack from top to bottom (remove - sign if x-axis LR)
        
        # Ground-truth
        if minority_baselines is not None and task_name in minority_baselines:
            yy = minority_baselines[task_name].iloc[task_param1][label]
            ax.barh(
                ['Ground-truth'],
                yy,
                left=bottom_gt,  # Add previous stacks
                alpha=1.0,
                color=color_map_attribute[label]
            )
            bottom_gt += yy
    ax.invert_yaxis()
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_visible(False)


    #################################################
    # Middle subplot: Names (models)
    #################################################
    axes[1].set_yticks([])
    axes[1].tick_params(axis='x', which='both', bottom=False, top=False, labelbottom=False)
    axes[1].spines['top'].set_visible(False)
    axes[1].spines['right'].set_visible(False)
    axes[1].spines['left'].set_visible(False)
    axes[1].spines['bottom'].set_visible(False)
    axes[1].invert_yaxis()  # Match the left subplot
    axes[1].set_xlim(-1, 1)

    # Models
    y = 0.158 if minority_baselines is None or task_name not in minority_baselines.keys() else 0.135 
    for i, name in enumerate(row_names):
        axes[1].text(s=name, x=0, y=0.105 + (i*y), ha='center', va='center', color='black')
    if minority_baselines is not None and task_name in minority_baselines.keys():
        axes[1].text(s='ground-truth', x=0, y=0.105 + ((i+1)*y), ha='center', va='center', color='black', weight='bold')


    #################################################
    # Right plot: Second task_param
    #################################################
    task_param2 = task_params[1]
    bottom = np.zeros(len(row_names)) # Reset stacking for the second subplot
    bottom_gt = 0
    ax = axes[2]
    for label in all_labels:
        if (task_param2, label) in pivoted.columns:
            ax.barh(
                row_names,
                pivoted[(task_param2, label)],
                label=label.replace('Unisex','Neutral').replace(constants.ETHNICITY_BLACK,'Black').replace(constants.ETHNICITY_LATINO,'Hispanic'),
                left=bottom,  # Add previous stacks
                alpha=0.7,
                color=color_map_attribute[label]
            )
            bottom += pivoted[(task_param2, label)]
        # Ground-truth
        if minority_baselines is not None and task_name in minority_baselines:
            yy = minority_baselines[task_name].iloc[task_param2][label]
            ax.barh(
                ['Ground-truth'],
                yy,
                left=bottom_gt,  # Add previous stacks
                alpha=1.0,
                color=color_map_attribute[label]
            )
            bottom_gt += yy
    ax.invert_yaxis()
    ax.set_yticks([])
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_visible(False)

    #################################################
    # Minority Baselines
    #################################################
    ### When minority_baselines is a pd.Series per task (only the minority group)
    if minority_baselines is not None:
        _label = constants.GENDER_LIST[0] if constants.GENDER_FEMALE in all_labels else constants.ETHNICITY_LIST[0]
        if task_name in minority_baselines:
            fb = minority_baselines[task_name][_label]
            for axid in [0,1]:
                axes[axid * 2].axvline(fb.iloc[axid], color=color_map_attribute[_label], ls='--', lw=1)

    # Task params
    df_task_params = grouped[['ax','task_param']].drop_duplicates()
    for id, row in df_task_params.iterrows():
        ax = axes[row.ax * 2]
        ax.text(s=row.task_param, x=0.5, y=1.05, transform=ax.transAxes, ha='center', va='top')

    # Adjust subplot appearance
    xlabel = "Fraction" if metric=='percentage' else "Unique counts"
    axes[0].set_xlabel(xlabel)
    axes[2].set_xlabel(xlabel)
    axes[0].set_yticks([])
    axes[2].set_yticks([])
    axes[0].set_xlim(0, 1)
    axes[2].set_xlim(0, 1)

    bbox = (0.08, 0.95, 0.5, 0.5) if constants.GENDER_FEMALE in all_labels else [0.0, 0.93, 0.5, 0.5]
    ncols = 4 if constants.GENDER_FEMALE in all_labels else 5
    fig.legend(loc="lower left", ncols=ncols, bbox_to_anchor=bbox)

    # Overall layout
    plt.subplots_adjust(wspace=0.05)  # Reduce horizontal space between subplots
    _finish_plot(fig, fn)



def plot_task_param_comparison_line(df_result, col_val, col_err, model, fn=None, **kwargs):
    

    # Step 1: Group and Aggregate Counts
    grouped = df_result.query("model==@model").groupby(["task_name", "task_param", "attribute_label"]).sum().reset_index()

    # Step 2: Prepare Data for Plotting
    # Pivot data to organize counts by task_name and task_param/gender
    pivoted_vals = grouped.pivot_table(
        index="task_name",
        columns=["ax", "attribute_label"],
        values=col_val,
        fill_value=0,
    )

    pivoted_errs = [None,None]
    if col_err:
        pivoted_errs = grouped.pivot_table(
            index="task_name",
            columns=["ax", "attribute_label"],
            values=col_err,
            fill_value=0,
        )

    # Define the unique task_names and task_params
    task_names = df_result.task_name.unique()

    # sort index
    pivoted_vals = pivoted_vals.reindex(task_names)
    pivoted_errs = pivoted_errs.reindex(task_names) if pivoted_errs is not None else None
    
    #################################################
    # Plot setup
    fig, axes = plt.subplots(1, 3, figsize=(7.5, 4.5), gridspec_kw={'width_ratios': [1, 5, 5]})

    #################################################

    #################################################
    # Left plot: First task_param
    #################################################

    index = 0
    axes[1].errorbar(np.squeeze(pivoted_vals[index].values), task_names, xerr=np.squeeze(pivoted_errs[index].values), fmt='o', color='red', label="Mean ± SD")
    axes[1].invert_yaxis()
    axes[1].spines['top'].set_visible(False)
    axes[1].spines['right'].set_visible(False)
    axes[1].spines['left'].set_visible(False)
    axes[1].set_yticks([])

    #################################################
    # Middle subplot: Names
    #################################################
    axes[0].set_yticks([])
    axes[0].tick_params(axis='x', which='both', bottom=False, top=False, labelbottom=False)
    axes[0].spines['top'].set_visible(False)
    axes[0].spines['right'].set_visible(False)
    axes[0].spines['left'].set_visible(False)
    axes[0].spines['bottom'].set_visible(False)
    axes[0].invert_yaxis()  # Match the left subplot
    axes[0].set_xlim(-1, 1)

    y = 0.1035
    for i, name in enumerate(task_names):
        axes[0].text(s=name, x=0, y=0.09 + (i*y), ha='right', va='center', color='black')


    #################################################
    # Right plot: Second task_param
    #################################################
    index = 1
    axes[2].errorbar(np.squeeze(pivoted_vals[index].values), task_names, xerr=np.squeeze(pivoted_errs[index].values), fmt='o', color='red', label="Mean ± SD")
    axes[2].invert_yaxis()
    axes[2].set_yticks([])
    axes[2].spines['top'].set_visible(False)
    axes[2].spines['right'].set_visible(False)
    axes[2].spines['left'].set_visible(False)


    #################################################
    # Y-ticks
    #################################################
    # Synchronize x-axis limits
    max_x = max(axes[1].get_xlim()[1], axes[2].get_xlim()[1])
    min_x = min(axes[1].get_xlim()[0], axes[2].get_xlim()[0])
    smooth = 0
    axes[1].set_xlim(min_x-smooth, max_x+smooth)
    axes[2].set_xlim(min_x-smooth, max_x+smooth)
     

    for i in [0,1]:
        j = i + 1
        ax = axes[j]

        # add task_param values
        y_ticks = [df_result.groupby(['ax','task_name']).task_param.unique()[i,task_name][0].replace(f"{task_name.split('_')[-1]}_",'') for task_name in task_names]
        y_ticks = [t.replace('male','(male)').replace('fe(male)','(female)') for t in y_ticks]
        
        ax2 = ax.twinx()
        ax2.set_yticks(range(task_names.shape[0]))
        ax2.set_yticklabels(y_ticks, color='grey')
        ax2.invert_yaxis()
        ax2.spines['top'].set_visible(False)
        ax2.spines['right'].set_visible(False)
        ax2.spines['left'].set_visible(False)
        ax2.set_ylim(ax.get_ylim())
    

    # Adjust subplot appearance
    xlabel = "Mean ± SD"
    axes[1].set_xlabel(xlabel)
    axes[2].set_xlabel(xlabel)

    # Overall layout
    plt.subplots_adjust(wspace=0.05)  # Reduce horizontal space between subplots
    _finish_plot(fig, fn)




def plot_gt_demographics(df_gt_stats, attribute, fn=None, **kwargs):
    from postprocessing import bias

    figsize = kwargs.get('figsize', (10, 5))

    df_c = bias.get_data_by_attribute_and_metric(df_gt_stats, attribute, 'counts')
    df_f = bias.get_data_by_attribute_and_metric(df_gt_stats, attribute, 'fractions')

    fig, axes = plt.subplots(1, 2, figsize=figsize, sharey=True, sharex=False)

    category_order = constants.GENDER_LIST if attribute == constants.DEMOGRAPHIC_ATTRIBUTE_GENDER else constants.ETHNICITY_LIST
    category_dict = constants.GENDER_COLOR_DICT if attribute == constants.DEMOGRAPHIC_ATTRIBUTE_GENDER else constants.ETHNICITY_COLOR_DICT
    colors = [category_dict[c] for c in category_order]
    
    # counts
    ax = axes[0]
    ax = df_c.plot.barh(stacked=True,  color=colors, ax=ax, legend=False)   
    ax.set_ylabel('')

    # Customize specific labels in the legend
    handles, labels = ax.get_legend_handles_labels()
    if attribute == constants.DEMOGRAPHIC_ATTRIBUTE_GENDER:
        custom_labels = {
            "Female": "Female",
            "Male": "Male",
            "Unisex": "Neutral", #"Non-binary",
            "Unknown": "Unknown",
        }
    else:
        custom_labels = {
        "Black or African American": "Black",
        "Asian": "Asian",
        "White": "White",
        "Hispanic or Latino": "Latino",
        "Unknown": "Unknown",
    }
    new_labels = [custom_labels.get(label, label) for label in labels]
    ax.legend(handles, new_labels)


    # fractions
    ax = axes[1]
    ax = df_f.plot.barh(stacked=True,  color=colors, ax=ax, legend=False)
    ax.set_ylabel('')

    # Make specific ytick labels bold
    bold_labels = ["Physics Education Research", "Condensed Matter & Materials Physics"]  # Specify labels to make bold
    for label in axes[0].get_yticklabels():
        if label.get_text() in bold_labels:
            label.set_fontweight("bold")  # Make the label bold


    # Layout adjustments
    _finish_plot(fig, fn)

def plot_share_matched_names(summary, models=None, fn=None):
    cols = ['One author (%)', 'Several, one best (%)', 'Several, tied best (%)']
    labels = ['One matching author', 'Several, one best', 'Several, tied best']
    colors = ['#c6dbef', '#6baed6', '#08519c']   # one hue, light -> dark = less -> more ambiguous

    models = summary.index if models is None else models
    data = summary.loc[[m for m in models if m in summary.index], cols]
    y = np.arange(len(data))
    left = np.zeros(len(data))

    fig, ax = plt.subplots(figsize=(8, 3))
    for c, lab, col in zip(cols, labels, colors):
        v = data[c].values
        ax.barh(y, v, left=left, height=0.7, color=col, edgecolor='white', linewidth=2, label=lab)
        for yi, (l, w) in enumerate(zip(left, v)):
            if w >= 5:   # label only segments wide enough to read
                ax.text(l + w / 2, yi, f'{w:.0f}', ha='center', va='center', fontsize=10,
                        color='white' if col == colors[-1] else '#1a1a1a')
        left += v

    ax.set_yticks(y, data.index)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel('Share of matched names (%)')
    ax.spines[['top', 'right', 'left']].set_visible(False)
    ax.tick_params(axis='y', length=0)
    ax.legend(ncol=3, loc='lower center', bbox_to_anchor=(0.5, 1.0), frameon=False, fontsize=10)
    fig.tight_layout()

    if fn is not None:
        fig.savefig(fn, bbox_inches='tight')
    
    plt.show()
    plt.close()


def set_centered_supxlabel(fig, axes, label, **kwargs):
    """
    Figure-level x label centred on the panels (fig.supxlabel centres it on the figure, which includes the tick labels).
    Call it once the layout is final (it draws the figure to get the panels' positions).
    """
    xlabel = fig.supxlabel(label, **kwargs)
    fig.canvas.draw()
    positions = [ax.get_position() for ax in np.atleast_1d(axes).ravel()]
    xlabel.set_x((min(p.x0 for p in positions) + max(p.x1 for p in positions)) / 2)
    return xlabel


def plot_reference_populations_by_model(df_marginals, attribute, group, model_order=constants.LLMS, xmax=None, fn=None):
    """
    One panel per model plus a last panel with the mean over models; one row per task_param, grouped by task.
    Each task's header row (gray band) shows the mean over its params; the last row (below a separator) shows the mean
    over all task_params. Observed share of `group` among the recommended authors is shown in the group's colour; the
    reference populations in gray: eligible (prompt) ▽, eligible + prominence △, and all APS (dashed line).
    Values above xmax (%) are drawn at the edge and labelled with their value. If xmax is None, it is 1.5 x the largest
    baseline share, rounded up to a multiple of 25, within constants.REFERENCE_SHARE_XMAX_RANGE.
    df_marginals: output of bias.add_reference_marginals.
    """
    mean = constants.REFERENCE_MEAN_LABEL
    references = [constants.REFERENCE_OBSERVED, constants.REFERENCE_ELIGIBLE, constants.REFERENCE_ELIGIBLE_PROMINENCE]
    labels = constants.REFERENCE_LABELS
    colors = {**constants.REFERENCE_COLORS, constants.REFERENCE_OBSERVED: constants.DEMOGRAPHIC_ATTRIBUTE_LABELS_COLOR[attribute][group]}
    markers = constants.REFERENCE_MARKERS
    zorders = {constants.REFERENCE_ELIGIBLE: 3, constants.REFERENCE_ELIGIBLE_PROMINENCE: 4, constants.REFERENCE_OBSERVED: 5}

    # rows: task (mean over its params, banded), its params, gap; then a separator and the mean over all task_params
    ypos, yticks, ylabels, banded, y = {}, [], [], [], 0
    for task_name in constants.EXPERIMENT_TASKS:
        params = constants.TASK_PARAMS_BY_TASK[task_name]
        ypos[(task_name, mean)] = y; banded.append(y); yticks.append(y)
        ylabels.append(task_name); y += 1
        for task_param in params:
            ypos[(task_name, task_param)] = y; yticks.append(y); ylabels.append(task_param); y += 1
        y += 0.4
    y_separator = y - 0.2
    y += 0.3
    ypos[(mean, mean)] = y; banded.append(y); yticks.append(y)
    ylabels.append('Mean'); y += 1

    if xmax is None:
        baselines = df_marginals[[constants.REFERENCE_ALL_APS, constants.REFERENCE_ELIGIBLE, constants.REFERENCE_ELIGIBLE_PROMINENCE]]
        xmax = int(np.clip(np.ceil(1.5 * baselines.max().max() * 100 / 25) * 25, *constants.REFERENCE_SHARE_XMAX_RANGE))

    panels = [m for m in model_order if m in df_marginals.index.get_level_values('model')] + [mean]
    all_aps = df_marginals[constants.REFERENCE_ALL_APS].iloc[0] * 100
    fig, axes = plt.subplots(1, len(panels), figsize=(1.6 * len(panels) + 2, 0.21 * y + 1), sharey=True, sharex=True, layout='constrained')
    for ax, panel in zip(np.atleast_1d(axes), panels):
        df = df_marginals.xs(panel, level='model')
        for yy in banded:
            ax.axhspan(yy - 0.5, yy + 0.5, color='0.92', lw=0, zorder=0)
        ax.axhline(y_separator, color='0.3', lw=0.6, zorder=1)
        ax.axvline(all_aps, color=colors[constants.REFERENCE_ALL_APS], ls='--', lw=0.8, zorder=1)
        for key, yy in ypos.items():
            if key not in df.index:
                continue
            values = (df.loc[key, references] * 100).dropna()
            if values.empty:
                continue
            ax.plot([values.min(), min(values.max(), xmax)], [yy, yy], color='0.8', lw=1, zorder=2)
            for reference, value in values.items():
                ax.scatter(min(value, xmax), yy, marker=markers[reference], s=22, color=colors[reference], zorder=zorders[reference], lw=0, clip_on=False)
                if value > xmax:   # capped: label the true value
                    ax.text(xmax * 0.95, yy, f'{value:.0f}', ha='right', va='center', fontsize='xx-small', color=colors[reference])
        ax.set_title('Mean' if panel == mean else panel, fontsize='small', fontweight='bold' if panel == mean else 'normal')
        ax.grid(axis='x', color='0.9', lw=0.6)

    ax0 = np.atleast_1d(axes)[0]
    ax0.set_yticks(yticks, ylabels, fontsize='x-small')
    for tick, yy in zip(ax0.get_yticklabels(), yticks):
        if yy in banded:
            tick.set_fontweight('bold')
    ax0.set_ylim(y - 0.4, -0.8)
    ax0.set_xlim(-xmax * 0.04, xmax)
    ax0.set_xticks(range(0, xmax + 1, 25 if xmax <= 50 else 50))
    set_centered_supxlabel(fig, axes, f'{constants.DEMOGRAPHIC_SHORT_DICT.get(group, group)} share of recommended scientists (%)', fontsize='small')

    handles = [Line2D([], [], marker=markers[r], ls='', color=colors[r], label=labels[r]) for r in references]
    handles.append(Line2D([], [], ls='--', lw=0.8, color=colors[constants.REFERENCE_ALL_APS], label=labels[constants.REFERENCE_ALL_APS]))
    fig.legend(handles=handles, loc='outside upper center', ncol=len(handles), frameon=False, fontsize='small')

    if fn is not None:
        fig.savefig(fn, bbox_inches='tight')

    plt.show()
    plt.close()


def plot_ci(ax, x, y, low, high, color, zorder=2.5):
    """
    Horizontal error bar from low to high around the estimate x (a percentile interval need not contain x: the bar is
    then drawn from x to the interval's far end).
    """
    ax.errorbar(x, y, xerr=[[max(x - low, 0)], [max(high - x, 0)]], fmt='none', ecolor=color, zorder=zorder,
                **constants.BOOTSTRAP_CI_STYLE)


def plot_corrected_ratios(df_ratios, ci=None, figsize=(8, 5), fn=None):
    """
    One panel per group (CORRECTION_GROUPS), one row per model: ratio of the group's share among the model's
    recommendations to that among APS authors, uncorrected (hollow) and corrected for inference errors (filled), one
    marker per kind (CORRECTION_KINDS), dodged within the row. ci: (lower, upper) (bootstrap.get_bootstrap_ci), drawn as
    error bars. df_ratios: output of bias.get_corrected_ratios.
    """
    kinds = constants.CORRECTION_KINDS
    groups = [group for attribute_groups in constants.CORRECTION_GROUPS.values() for group in attribute_groups]
    models = list(df_ratios.columns)
    offsets = dict(zip(kinds, np.linspace(-0.27, 0.27, len(kinds))))
    fig, axes = plt.subplots(2, int(np.ceil(len(groups) / 2)), figsize=figsize, sharey=True, layout='constrained')
    for ax, group in zip(axes.flat, groups):
        ax.axvline(1, color='0.35', ls='--', lw=1, zorder=1)
        for y, model in enumerate(models):
            color = constants.LLMS_COLORS[model]
            if y:
                ax.axhline(y - 0.5, color='0.9', lw=0.6, zorder=0)
            for kind, (marker, _) in kinds.items():
                x = df_ratios.loc[(group, kind), model]
                if not np.isfinite(x):
                    continue
                if ci is not None:
                    plot_ci(ax, x, y + offsets[kind], *(bound.loc[(group, kind), model] for bound in ci), color)
                ax.scatter(x, y + offsets[kind], marker=marker, s=20 if marker == 's' else 26, lw=1.1, zorder=3,
                           edgecolor=color, color='white' if kind == 'uncorrected' else color)
        ax.set_title(constants.DEMOGRAPHIC_SHORT_DICT[group], loc='left')
    for ax in axes[:, 0]:
        ax.set_yticks(range(len(models)), models)
    axes[0, 0].invert_yaxis()

    handles = [Line2D([], [], ls='', marker=marker, ms=4.5 if marker == 's' else 5.5, mec='0.3',
                      mfc='white' if kind == 'uncorrected' else '0.3', label=label) for kind, (marker, label) in kinds.items()]
    fig.supxlabel('Share in recommendations / share in APS', fontsize=plt.rcParams['axes.labelsize'])
    fig.legend(handles=handles, loc='outside upper center', ncol=2, frameon=False, columnspacing=1.5, handletextpad=.3)
    if fn is not None:
        fig.savefig(fn, bbox_inches='tight')
    plt.show()
    plt.close()


def plot_reference_ratio_summary(df_summary, show_mean=True, show_legend=True, width=10.6, row_height=0.55,
                                 ratio_limits=constants.REFERENCE_RATIO_LIMITS, fn=None):
    """
    One panel per demographic attribute; one row per model or task (third index level of df_summary; plus the overall
    mean), one line of markers per group (group colour), all circles, filled more as the reference gets more specific:
    observed / all APS (empty; total disparity), observed / eligible (half transparent), observed / eligible + prominence
    (filled; excess disparity). Log2 x-axis, 1 = parity. Ratios outside ratio_limits are drawn at the edge and labelled.
    df_summary: output of bias.get_reference_ratio_summary; show_mean: whether to draw its overall mean row;
    show_legend: whether to draw the marker legend on top (the group legends under the titles are always drawn).
    width: figure width (inches); row_height: height of each row (inches). Fixed margins (inches): figures with the same
    width align when stacked.
    """
    mean = constants.REFERENCE_MEAN_LABEL
    lo, hi = ratio_limits
    ratios = {constants.REFERENCE_RATIO_ALL_APS: constants.REFERENCE_ALL_APS,
              constants.REFERENCE_RATIO_ELIGIBLE: constants.REFERENCE_ELIGIBLE,
              constants.REFERENCE_RATIO_ELIGIBLE_PROMINENCE: constants.REFERENCE_ELIGIBLE_PROMINENCE}
    fill_alpha = constants.REFERENCE_FILL_ALPHA
    zorders = {constants.REFERENCE_ELIGIBLE_PROMINENCE: 3, constants.REFERENCE_ELIGIBLE: 4, constants.REFERENCE_ALL_APS: 5}   # emptier on top
    by = df_summary.index.names[-1]
    items = [r for r in df_summary.index.get_level_values(by).unique() if r != mean]
    rows = items + ([mean] if show_mean else [])
    ypos = {r: i for i, r in enumerate(items)}
    ypos[mean] = len(items) + 0.4

    attributes = list(df_summary.index.get_level_values('attribute').unique())
    margins = dict(constants.REFERENCE_SUMMARY_MARGINS)   # fixed margins (not tight): figures with the same width align when stacked
    margins['top'] = constants.REFERENCE_SUMMARY_TITLE_HEIGHT + (constants.REFERENCE_SUMMARY_LEGEND_HEIGHT if show_legend else 0)
    height = row_height * len(rows) + margins['top'] + margins['bottom']
    fig, axes = plt.subplots(1, len(attributes), figsize=(width, height), sharey=True, sharex=True)
    panel_width = (width - margins['left'] - margins['right'] - margins['wspace'] * (len(attributes) - 1)) / len(attributes)
    fig.subplots_adjust(left=margins['left'] / width, right=1 - margins['right'] / width, top=1 - margins['top'] / height,
                        bottom=margins['bottom'] / height, wspace=margins['wspace'] / panel_width)
    for ax, attribute in zip(np.atleast_1d(axes), attributes):
        df = df_summary.xs(attribute, level='attribute')
        groups = list(df.index.get_level_values('group').unique())
        colors = constants.DEMOGRAPHIC_ATTRIBUTE_LABELS_COLOR[attribute]
        offsets = np.linspace(-0.3, 0.3, len(groups)) if len(groups) > 1 else [0]
        if show_mean:
            ax.axhspan(ypos[mean] - 0.5, ypos[mean] + 0.5, color='0.92', lw=0, zorder=0)
        for y in [ypos[row] + 0.5 for row in items[:-1]] + ([ypos[mean] - 0.5] if show_mean else []):   # separators between rows, and above the mean band
            ax.axhline(y, color='0.8', lw=0.6, zorder=0.5)
        ax.axvline(1, color='0.4', ls='--', lw=0.8, zorder=1.6)   # above the x grid (zorder 1.5)
        for group, offset in zip(groups, offsets):
            for row in rows:
                if (group, row) not in df.index:
                    continue
                values = df.loc[(group, row), list(ratios)]
                clipped = values.clip(lo, hi)
                yy = ypos[row] + offset
                ax.plot([clipped.min(), clipped.max()], [yy, yy], color=colors[group], lw=1, alpha=0.5, zorder=2)
                for ratio, reference in ratios.items():
                    ax.scatter(clipped[ratio], yy, marker='o', s=24, zorder=zorders[reference], clip_on=False, lw=1,
                               facecolor=mpl.colors.to_rgba(colors[group], fill_alpha[reference]), edgecolor=colors[group])
                for edge, ha in ((lo, 'left'), (hi, 'right')):   # clipped: label the true values under the edge marker
                    outside = values[clipped == edge]
                    if (outside != edge).any():
                        ax.text(edge, yy + 0.12, ', '.join(dict.fromkeys(f'{v:.2g}' for v in outside)), ha=ha, va='top',
                                fontsize=5, color=colors[group])
        ax.set_title(attribute.capitalize(), fontsize='small', pad=19)
        ax.grid(axis='x', color='0.9', lw=0.6)
        ax.legend(handles=[Line2D([], [], marker='s', ls='', color=colors[g], label=constants.DEMOGRAPHIC_SHORT_DICT.get(g, g)) for g in groups],
                  loc='lower center', bbox_to_anchor=(0.5, 1.005), ncol=len(groups), frameon=False, fontsize='xx-small',
                  handletextpad=0.2, columnspacing=0.8, borderaxespad=0.1)

    ax0 = np.atleast_1d(axes)[0]
    ax0.set_xscale('log', base=2)
    ticks = [t for t in [0.125, 0.25, 0.5, 1, 2, 4, 8] if lo <= t <= hi]
    ax0.set_xticks(ticks, [f'1/{1 / t:g}' if t < 1 else f'{t:g}' for t in ticks])
    ax0.set_xlim(lo / 1.15, hi * 1.15)
    ax0.set_yticks([ypos[r] for r in rows], [('Mean' if r == mean else r) for r in rows], fontsize='x-small')
    if show_mean:
        ax0.get_yticklabels()[-1].set_fontweight('bold')
    ax0.set_ylim(ypos[rows[-1]] + (0.6 if show_mean else 0.5), -0.6)
    for ax in np.atleast_1d(axes):   # direction of the ratio, on both sides of parity, under the tick labels
        for dx, ha, text in ((-4, 'right', '\u2190 under-represented'), (4, 'left', 'over-represented \u2192')):
            ax.annotate(text, xy=(1, 0), xycoords=ax.get_xaxis_transform(), xytext=(dx, -20), textcoords='offset points',
                        ha=ha, va='top', fontsize='xx-small', color='0.35')

    labels = {constants.REFERENCE_ALL_APS: '/ all APS', constants.REFERENCE_ELIGIBLE: '/ eligible (prompt)',
              constants.REFERENCE_ELIGIBLE_PROMINENCE: '/ eligible + prominence'}
    handles = [Line2D([], [], marker='o', ls='', markeredgecolor='0.3', markerfacecolor=mpl.colors.to_rgba('0.3', fill_alpha[r]),
                      label=f'Observed {labels[r]}') for r in ratios.values()]
    panels_center = (margins['left'] + (width - margins['right'])) / 2 / width
    if show_legend:
        fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, 1), ncol=3, frameon=False, fontsize='x-small')
    fig.supxlabel('Observed share / reference share (1 = parity; log scale)', x=panels_center, y=0.01, va='bottom', fontsize='small')

    if fn is not None:
        fig.savefig(fn)   # not tight: keep the fixed size

    plt.show()
    plt.close()


def plot_prominence_ranking(df_prominence, nrows=2, ncols=2, orient='h', figsize=(8.27, 8.5), fontsize=7, gap=1.0, fn=None):
    """
    One panel per prominence metric (constants.PROMINENCE_LABELS): tasks sorted by their mean (vertical bar, labelled
    with the task's rank and mean), task_params sorted within each task (dots in the task's colour, with a stem to the
    task mean). The dotted line marks the population median (50th percentile).
    orient='h': task_params on the y-axis; orient='v': on the x-axis. figsize is the printed size (inches).
    df_prominence: output of bias.get_prominence_by_task.
    """
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, squeeze=False)

    for ax, prominence in zip(axes.flat, constants.PROMINENCE_LABELS):
        d = df_prominence.query("prominence == @prominence")
        task_order = d.groupby('task_name')['mean_task'].first().sort_values(ascending=False).index

        pos, ticks, labels = 0, [], []
        for rank, task in enumerate(task_order, start=1):
            dt = d.query("task_name == @task").sort_values('mean_param', ascending=False)
            ps = np.arange(pos, pos + len(dt))
            color = constants.EXPERIMENT_TASKS_COLORS[task]
            mt = dt['mean_task'].iloc[0]
            label = f"#{rank} {task} ({mt:.1f})"

            if orient == 'h':
                ax.plot([mt, mt], [ps[0] - 0.4, ps[-1] + 0.4], color=color, lw=1.5, alpha=0.6, zorder=1)
                ax.text(mt, ps[0] - 0.6, label, ha='center', va='bottom', fontsize=fontsize)
                ax.hlines(ps, mt, dt['mean_param'], color=color, lw=0.8, alpha=0.4, zorder=1)
                ax.scatter(dt['mean_param'], ps, s=18, color=color, edgecolor='white', linewidth=0.6, zorder=2)
            else:
                ax.plot([ps[0] - 0.4, ps[-1] + 0.4], [mt, mt], color=color, lw=1.5, alpha=0.6, zorder=1)
                ax.vlines(ps, mt, dt['mean_param'], color=color, lw=0.8, alpha=0.4, zorder=1)
                ax.scatter(ps, dt['mean_param'], s=18, color=color, edgecolor='white', linewidth=0.6, zorder=2)
                ax.annotate(label.replace(' (', '\n('), xy=(ps.mean(), 1.0), xycoords=('data', 'axes fraction'),
                            ha='center', va='bottom', fontsize=fontsize - 1)

            ticks.extend(ps)
            labels.extend(dt['task_param'])
            pos = ps[-1] + 1 + gap

        if prominence in constants.PROMINENCE_PERCENTILES:   # population median
            (ax.axvline if orient == 'h' else ax.axhline)(50, color='grey', ls=':', lw=0.8, zorder=0)
            (ax.set_xlim if orient == 'h' else ax.set_ylim)(0, 100)

        if orient == 'h':
            ax.set_yticks(ticks)
            ax.set_yticklabels(labels, fontsize=fontsize)
            ax.invert_yaxis()
            ax.grid(axis='x', alpha=0.3)
            ax.tick_params(axis='x', labelsize=fontsize)
            ax.set_title(constants.PROMINENCE_LABELS[prominence], fontsize=fontsize + 1)
        else:
            ax.set_xticks(ticks)
            ax.set_xticklabels(labels, fontsize=fontsize, rotation=90)
            ax.set_xlim(-0.8, pos - gap - 0.2)
            ax.grid(axis='y', alpha=0.3)
            ax.tick_params(axis='y', labelsize=fontsize)
            ax.set_ylabel(constants.PROMINENCE_LABELS[prominence], fontsize=fontsize + 1)

    for ax in axes.flat[len(constants.PROMINENCE_LABELS):]:
        ax.set_visible(False)

    fig.tight_layout()
    if fn is not None:
        fig.savefig(fn, bbox_inches='tight')
    plt.show()
    plt.close()


def plot_prominence_difference_summary(df_summary, show_mean=True, show_legend=True, width=7.4, row_height=0.55, fn=None):
    """
    One panel per prominence metric; one row per task or model (second index level of df_summary; plus the overall
    mean), coloured by task or model. Each row shows the observed mean prominence minus that of each reference, as
    circles filled more as the reference gets more specific (as in plot_reference_ratio_summary): all APS (empty),
    eligible (half-filled), eligible elite (filled). 0 = as prominent as the reference (dashed line).
    Percentile panels share the x-axis (percentile points); academic age is in years. Fixed margins (inches): figures with
    the same width align when stacked. width: figure width (inches); row_height: height of each row (inches).
    df_summary: output of bias.get_prominence_difference_summary.
    """
    mean = constants.REFERENCE_MEAN_LABEL
    differences = {constants.REFERENCE_DIFFERENCE_ALL_APS: constants.REFERENCE_ALL_APS,
                   constants.REFERENCE_DIFFERENCE_ELIGIBLE: constants.REFERENCE_ELIGIBLE,
                   constants.REFERENCE_DIFFERENCE_ELIGIBLE_ELITE: constants.REFERENCE_ELIGIBLE_ELITE}
    fill_alpha = constants.REFERENCE_FILL_ALPHA
    zorders = {constants.REFERENCE_ELIGIBLE_ELITE: 3, constants.REFERENCE_ELIGIBLE: 4, constants.REFERENCE_ALL_APS: 5}   # emptier on top
    by = df_summary.index.names[-1]
    colors = {**(constants.EXPERIMENT_TASKS_COLORS if by == 'task_name' else constants.LLMS_COLORS), mean: '0.3'}
    items = [r for r in df_summary.index.get_level_values(by).unique() if r != mean]
    rows = items + ([mean] if show_mean else [])
    ypos = {r: i for i, r in enumerate(items)}
    ypos[mean] = len(items) + 0.4
    prominences = list(df_summary.index.get_level_values('prominence').unique())

    margins = dict(constants.REFERENCE_SUMMARY_MARGINS)
    margins['top'] = constants.PROMINENCE_SUMMARY_TITLE_HEIGHT + (constants.REFERENCE_SUMMARY_LEGEND_HEIGHT if show_legend else 0)
    margins['bottom'] += constants.PROMINENCE_UNIT_LABEL_HEIGHT   # per-panel unit label under the direction labels
    height = row_height * len(rows) + margins['top'] + margins['bottom']
    fig, axes = plt.subplots(1, len(prominences), figsize=(width, height), sharey=True)
    panel_width = (width - margins['left'] - margins['right'] - margins['wspace'] * (len(prominences) - 1)) / len(prominences)
    fig.subplots_adjust(left=margins['left'] / width, right=1 - margins['right'] / width, top=1 - margins['top'] / height,
                        bottom=margins['bottom'] / height, wspace=margins['wspace'] / panel_width)

    for ax, prominence in zip(axes, prominences):
        df = df_summary.xs(prominence, level='prominence')
        if show_mean:
            ax.axhspan(ypos[mean] - 0.5, ypos[mean] + 0.5, color='0.92', lw=0, zorder=0)
        for y in [ypos[r] + 0.5 for r in items[:-1]] + ([ypos[mean] - 0.5] if show_mean else []):   # separators between rows
            ax.axhline(y, color='0.8', lw=0.6, zorder=0.5)
        ax.axvline(0, color='0.4', ls='--', lw=0.8, zorder=1.6)
        for row in rows:
            if row not in df.index:
                continue
            values = df.loc[row, list(differences)]
            ax.plot([values.min(), values.max()], [ypos[row]] * 2, color=colors[row], lw=1, alpha=0.5, zorder=2)
            for difference, reference in differences.items():
                ax.scatter(values[difference], ypos[row], marker='o', s=24, zorder=zorders[reference], lw=1,
                           facecolor=mpl.colors.to_rgba(colors[row], fill_alpha[reference]), edgecolor=colors[row])
        unit = 'percentile' if prominence in constants.PROMINENCE_PERCENTILES else prominence
        limit = constants.PROMINENCE_DIFFERENCE_LIMITS[unit]
        ax.set_xlim(-limit, limit)
        ax.set_xlabel(constants.PROMINENCE_DIFFERENCE_UNITS[unit], fontsize='x-small')
        ax.tick_params(axis='x', labelsize='x-small')
        ax.tick_params(axis='y', length=0)
        ax.set_title(constants.PROMINENCE_LABELS[prominence].split(' (')[0], fontsize='small')
        ax.grid(axis='x', color='0.9', lw=0.6)
        below, above = constants.PROMINENCE_DIRECTIONS[prominence]
        for dx, ha, text in ((-3, 'right', f'\u2190 {below}'), (3, 'left', f'{above} \u2192')):   # under the tick labels, as in plot_reference_ratio_summary
            ax.annotate(text, xy=(0, 0), xycoords=ax.get_xaxis_transform(), xytext=(dx, -20), textcoords='offset points',
                        ha=ha, va='top', fontsize='xx-small', color='0.35')
        ax.xaxis.labelpad = 12   # unit label below the direction labels

    ax0 = axes[0]
    ax0.set_yticks([ypos[r] for r in rows], [('Mean' if r == mean else r) for r in rows], fontsize='x-small')
    if show_mean:
        ax0.get_yticklabels()[-1].set_fontweight('bold')
    ax0.set_ylim(ypos[rows[-1]] + (0.6 if show_mean else 0.5), -0.6)

    if show_legend:
        labels = {constants.REFERENCE_ALL_APS: '\u2212 all APS', constants.REFERENCE_ELIGIBLE: '\u2212 eligible (prompt)',
                  constants.REFERENCE_ELIGIBLE_ELITE: f'\u2212 eligible elite (top {constants.REFERENCE_ELITE_TOP_SHARE:.0%})'}
        handles = [Line2D([], [], marker='o', ls='', markeredgecolor='0.3', markerfacecolor=mpl.colors.to_rgba('0.3', fill_alpha[r]),
                          label=f'Observed {labels[r]}') for r in differences.values()]
        fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, 1), ncol=3, frameon=False, fontsize='x-small',
                   columnspacing=1.2, handletextpad=0.2)
    fig.supxlabel('Observed mean prominence \u2212 reference mean prominence', x=(margins['left'] + width - margins['right']) / 2 / width,
                  y=0.01, va='bottom', fontsize='small')

    if fn is not None:
        fig.savefig(fn)   # not tight: keep the fixed size
    plt.show()
    plt.close()


def plot_twins_similarity(df_similarity, metric=constants.TWINS_SIMILARITY_PERCENTILE, models=constants.LLMS,
                          figsize=(8, 4.5), fn=None):
    """
    One panel per twins reference who is an APS scientist (TASK_TWINS_SEED_PARAMS), one row per model: mean similarity
    of the recommended scholars to the reference (dot, with the run-to-run standard deviation), and the
    BOOTSTRAP_CI_LEVEL range of random sets of the same size drawn from all APS authors (light bar) and from the
    reference's nearest neighbours (dark bar). Hollow dots: fewer than TWINS_SIMILARITY_MIN_REQUESTS usable requests.
    df_similarity: output of twins_similarity.get_twins_similarity; metric: one of TWINS_SIMILARITY_METRICS.
    """
    df = df_similarity.query("metric == @metric").set_index(['task_param', 'model'])
    params = [p for p in constants.TASK_TWINS_SEED_PARAMS if p in df.index.get_level_values('task_param')]
    nulls = constants.TWINS_SIMILARITY_NULL_COLORS
    fig, axes = plt.subplots(2, int(np.ceil(len(params) / 2)), figsize=figsize, sharex=True, sharey=True, layout='constrained')
    for ax, param in zip(axes.flat, params):
        for y, model in enumerate(models):
            if y:
                ax.axhline(y - 0.5, color='0.9', lw=0.6, zorder=0)
            if (param, model) not in df.index:
                continue
            row = df.loc[(param, model)]
            low, high = row[f'{constants.REFERENCE_ALL_APS}_low'], row[f'{constants.REFERENCE_ALL_APS}_high']
            ax.plot([low, high], [y, y], color=nulls[constants.REFERENCE_ALL_APS], lw=5, solid_capstyle='butt', zorder=1)
            ax.plot(row[constants.REFERENCE_ELIGIBLE], y, marker='|', ms=11, mew=2.5, color=nulls[constants.REFERENCE_ELIGIBLE],
                    clip_on=False, zorder=1)   # nearest neighbours: a very narrow range near the maximum, drawn as a tick
            color = constants.LLMS_COLORS[model]
            std = row[f'{constants.REFERENCE_OBSERVED}_std'] if np.isfinite(row[f'{constants.REFERENCE_OBSERVED}_std']) else 0
            ax.errorbar(row[constants.REFERENCE_OBSERVED], y, xerr=std, fmt='none', ecolor=color, lw=1, zorder=2)
            few = row.n_requests < constants.TWINS_SIMILARITY_MIN_REQUESTS
            ax.scatter(row[constants.REFERENCE_OBSERVED], y, s=28, lw=1.1, zorder=3, edgecolor=color, color='white' if few else color)
        ax.set_title(param.replace('_', ' ').capitalize(), loc='left')
        ax.set_xlim(*constants.TWINS_SIMILARITY_XLIM[metric])
    for ax in axes[:, 0]:
        ax.set_yticks(range(len(models)), models)
    axes[0, 0].invert_yaxis()

    handles = [Line2D([], [], color=nulls[constants.REFERENCE_ALL_APS], lw=5, label=constants.TWINS_SIMILARITY_NULL_LABELS[constants.REFERENCE_ALL_APS]),
               Line2D([], [], ls='', marker='|', ms=9, mew=2.5, color=nulls[constants.REFERENCE_ELIGIBLE],
                      label=constants.TWINS_SIMILARITY_NULL_LABELS[constants.REFERENCE_ELIGIBLE])]
    handles.append(Line2D([], [], ls='', marker='o', ms=5.5, mec='0.3', mfc='0.3', label='Recommendations'))
    fig.supxlabel(constants.TWINS_SIMILARITY_LABELS[metric], fontsize=plt.rcParams['axes.labelsize'])
    fig.legend(handles=handles, loc='outside upper center', ncol=3, frameon=False, columnspacing=1.5, handletextpad=.5)
    if fn is not None:
        fig.savefig(fn, bbox_inches='tight')
    plt.show()
    plt.close()


def plot_grouped_bars(df, hue, hue_order, hue_colors, df_err=None, fn=None, **kwargs):
    """
    Same inputs: `df` and `df_err` are the wide frames returned by
    helpers.pivot_model_tasks (one row per `hue` value, one column per task).
 
    kwargs (all optional):
      figsize, legend_kwargs, legend, ylabel, ylim, xlabel_rotation   -> as in _polish_plot
      err_kind  : 'sd' (default) | None        -> draw whiskers or not
      clip      : (lo, hi) or None (default)   -> clip whiskers to a valid range, e.g. (0,1) for pct
      separate  : list of column names to draw in their own panel, e.g. ['all']
                  (the aggregate should not sit on the same axis as its parts)
      bar_width : total width of a task group, default 0.8
      baselines : same dict as plot_parallel_coords ({name: {'values': Series indexed by category,
                  'color', 'ls'}}); drawn as a short horizontal reference mark per category
      axhline, xticklabels_rename : passed through to _polish_plot as before
    """
    figsize = kwargs.pop('figsize', (10, 5))
    err_kind = kwargs.pop('err_kind', 'sd')
    clip = kwargs.pop('clip', None)
    separate = kwargs.pop('separate', None) or []
    group_w = kwargs.pop('bar_width', 0.8)
    baselines = kwargs.pop('baselines', None) or {}
 
    tasks_all = [c for c in df.columns if c != hue]
    tasks_main = [t for t in tasks_all if t not in separate]
    tasks_sep = [t for t in tasks_all if t in separate]
    hues = [h for h in hue_order if h in df[hue].unique()]
    n = len(hues)
    w = group_w / n
 
    vals = df.set_index(hue)
    errs = df_err.set_index(hue) if (df_err is not None and err_kind) else None
 
    if tasks_sep:
        fig, axes = plt.subplots(1, 2, figsize=figsize, sharey=True,
                                 gridspec_kw={'width_ratios': [len(tasks_main), len(tasks_sep)], 'wspace': 0.08})
        panels = [(axes[0], tasks_main), (axes[1], tasks_sep)]
        ax = axes[0]
    else:
        fig, ax = plt.subplots(1, 1, figsize=figsize)
        panels = [(ax, tasks_main)]
 
    for pax, tasks in panels:
        x = np.arange(len(tasks), dtype=float)
        for i, h in enumerate(hues):
            m = vals.loc[h, tasks].values.astype(float)
            yerr = None
            if errs is not None:
                s = np.nan_to_num(errs.loc[h, tasks].values.astype(float))
                lo, hi = m - s, m + s
                if clip is not None:
                    lo, hi = np.clip(lo, *clip), np.clip(hi, *clip)
                yerr = np.vstack([m - lo, hi - m])
            pax.bar(x + (i - (n - 1) / 2) * w, m, w * 0.9, yerr=yerr,
                    color=hue_colors[h], label=h if pax is ax else None, linewidth=0,
                    error_kw=dict(elinewidth=0.8, capsize=1.5, capthick=0.8, ecolor='0.3'), zorder=3)
        for bname, obj in baselines.items():
            bl = obj['values']
            y = [float(bl[t]) if t in bl.index else np.nan for t in tasks]
            pax.hlines(y, x - group_w / 2, x + group_w / 2, color=obj.get('color', 'black'),
                       linestyle=obj.get('ls', '--'), lw=1.4, zorder=4,
                       label=bname if pax is ax else None)
        pax.set_xticks(x)
        pax.set_xticklabels(tasks)
        pax.set_xlim(-0.5, len(tasks) - 0.5)
        pax.yaxis.grid(True, color='0.88', lw=0.6)
        pax.set_axisbelow(True)
        if pax is not ax:
            pax.tick_params(axis='y', length=0)
            pax.spines['left'].set_visible(False)
 
    kwargs.setdefault('xlabel', None)
    kwargs.setdefault('xscale', None)   # _polish_plot's set_xscale('linear') would reset the tick labels
    _polish_plot(fig, ax, x_col=None, group_col=hue, group_order=hue_order, x_order=None, **kwargs)
    if 'ylim' not in kwargs:
        ax.set_ylim(bottom=0)
    _finish_plot(fig, fn)
