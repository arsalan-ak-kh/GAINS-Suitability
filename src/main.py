# main.py

from data_loader_bilinear import interpolate_gravity
from mca import calculate_mca
import numpy as np
import matplotlib.pyplot as plt


# ---- Grid sweep settings ----
HEADINGS = (0, 45, 90, 135)
STRIDE = 5  # evaluate every STRIDE-th DGM node. Start coarse, then reduce for finer maps.
PLOT_SINGLE_POSITION = True  # also run the detailed plots for one position (grid centre)


def main():

    print("Starting gravity interpolation...")

    interpolated_data, interpolator = interpolate_gravity(
        grid_size=200,
        show_plot=False
    )

    print("\nInterpolation complete.")
    print("Number of interpolated points:", len(interpolated_data))

    # Axes of the DGM the interpolator was built from (latitude, longitude).
    lat_axis, lon_axis = interpolator.grid # this is the lat , long of the original grav values
    lats = lat_axis[::STRIDE] # makes its own axis from the real lat 
    lons = lon_axis[::STRIDE]

    # ------------------------------------------------
    # Optional: detailed MCA plots for a single position (grid centre)
    # ------------------------------------------------
    if PLOT_SINGLE_POSITION:

        centre_lat = lat_axis[len(lat_axis) // 2] # picks the centre location from line 29
        centre_lon = lon_axis[len(lon_axis) // 2]

        print(f"\nStarting MCA calculation at ({centre_lat}, {centre_lon})...")

        results = calculate_mca(
            interpolator=interpolator,
            headings=HEADINGS,
            true_lat=centre_lat,
            true_long=centre_lon
        )

        print("\nMCA calculation complete.")

        plot_mca_results(
            results,
            search_area_radius=9
        )

    # ------------------------------------------------
    # Slide true_lat / true_lon across the whole DGM
    # ------------------------------------------------
    print("\nStarting MCA sweep over the DGM...")

    success_maps = sweep_dgm(interpolator, lats, lons, HEADINGS)

    np.savez(
        "mca_success_maps.npz",
        lats=lats,
        lons=lons,
        headings=np.array(HEADINGS),
        **{f"heading_{h}": success_maps[h] for h in HEADINGS}
    )

    print("\nMCA sweep complete. Saved to mca_success_maps.npz")

    plot_success_maps(success_maps, lats, lons)


def sweep_dgm(interpolator, lats, lons, headings):
    """
    Call calculate_mca once per heading per position.

    A failure for one heading (edge of the map, numerical underflow,
    degenerate covariance) only leaves NaN for that heading at that
    position, so the other headings are not discarded.
    """

    success_maps = {
        heading: np.full((len(lats), len(lons)), np.nan)
        for heading in headings
    }

    n_failed = 0

    for i, lat in enumerate(lats):

        for j, lon in enumerate(lons):

            for heading in headings:

                try:
                    result = calculate_mca(
                        interpolator=interpolator,
                        headings=(heading,),
                        true_lat=lat,
                        true_long=lon
                    )

                    success_maps[heading][i, j] = (
                        result[heading]["probability_of_success"]
                    )

                except (ValueError, ArithmeticError, np.linalg.LinAlgError) as error:

                        n_failed += 1

                        print(
                            f"FAILED: lat={lat:.4f}, lon={lon:.4f}, "
                            f"heading={heading}°, reason={error}"
                        )
                        if lon > 141.5 and lat > 27.2 and lat < 30.2 and lon < 143:

                            print("Investigating failed location:")
                            print("Latitude:", lat)
                            print("Longitude:", lon)
                            print("Heading:", heading)
                            print("Error:", error)

        print(f"Row {i + 1}/{len(lats)} done")

    total = len(lats) * len(lons) * len(headings)
    print(f"Failed (NaN) evaluations: {n_failed} of {total}")

    return success_maps


def plot_success_maps(success_maps, lats, lons):

    for heading, grid in success_maps.items():


        total = grid.size
        failed = np.isnan(grid).sum()
        valid = total - failed

        print(f"\nHeading: {heading}°")
        print(f"Total locations: {total}")
        print(f"Successful calculations: {valid}")
        print(f"Failed calculations: {failed}")
        print(f"Failure percentage: {100 * failed / total:.2f}%")

        if valid > 0:
            print(f"Minimum probability: {np.nanmin(grid):.6f}")
            print(f"Maximum probability: {np.nanmax(grid):.6f}")

            plt.figure(figsize=(8, 6))

            mesh = plt.pcolormesh(
                lons,
                lats,
                grid,
                shading="auto",
                cmap="viridis",
                vmin=0,
                vmax=1
            )

            plt.colorbar(
                mesh,
                label="Probability of successful matching"
            )

            plt.xlabel("Longitude")
            plt.ylabel("Latitude")
            plt.title(f"MCA Success Probability Over DGM - Heading {heading}°")

            plt.show()


import numpy as np
import matplotlib.pyplot as plt


def plot_mca_results(results, search_area_radius):

    # Loop through each heading.
    for heading, result in results.items(): # 

        

        # Extract MCA results.
        W = result["W"]

        u_values = result["u_values"]
        v_values = result["v_values"]

        u_bar = result["u_bar"]
        v_bar = result["v_bar"]

        sigma_u = result["sigma_u"]
        sigma_v = result["sigma_v"]

        rho = result["rho"]

        # Generate coordinates for the analytical distribution.
        u_range = np.linspace(
            -search_area_radius,
            search_area_radius,
            100
        )

        v_range = np.linspace(
            -search_area_radius,
            search_area_radius,
            100
        )

        U, V = np.meshgrid(u_range, v_range)

        # Calculate the analytical probability distribution.
        P = (
            1 / (
                2 * np.pi * sigma_u * sigma_v
                * np.sqrt(1 - rho**2)
            )
        ) * np.exp(
            (-1 / (2 * (1 - rho**2))) * (
                ((U - u_bar) / sigma_u)**2
                - ((2 * rho * (U - u_bar) * (V - v_bar)) / (sigma_u * sigma_v))
                + ((V - v_bar) / sigma_v)**2
            )
        )


        # ------------------------------------------------
        # Figure 1: Discrete candidate matching probabilities
        # ------------------------------------------------

        plt.figure(figsize=(8, 6))

        scatter = plt.scatter(
            u_values,
            v_values,
            c=W,
            cmap="viridis",
            s=100
        )

        plt.colorbar(
            scatter,
            label="Posterior probability W(k)"
        )

        plt.scatter(
            0,
            0,
            color="red",
            marker="x",
            s=150,
            label="True position"
        )

        plt.scatter(
            u_bar,
            v_bar,
            color="white",
            edgecolors="black",
            marker="*",
            s=200,
            label="Weighted mean position"
        )

        plt.xlabel("East/West position error u (km)")
        plt.ylabel("North/South position error v (km)")
        plt.title(f"MCA Candidate Probabilities - Heading {heading}°")

        plt.legend()
        plt.grid()
        plt.axis("equal")
        plt.show()

        # ------------------------------------------------
        # Figure 2: Analytical probability distribution
        # ------------------------------------------------

        plt.figure(figsize=(8, 6))

        contour = plt.contourf(
            U,
            V,
            P,
            levels=30,
            cmap="viridis"
        )

        plt.colorbar(
            contour,
            label="Probability density p(u,v)"
        )

        plt.scatter(
            0,
            0,
            color="red",
            marker="x",
            s=150,
            label="True position"
        )

        plt.scatter(
            u_bar,
            v_bar,
            color="white",
            edgecolors="black",
            marker="*",
            s=200,
            label="Weighted mean position"
        )

        plt.xlabel("East/West position error u (km)")
        plt.ylabel("North/South position error v (km)")
        plt.title(f"Analytical MCA Distribution - Heading {heading}°")

        plt.legend()
        plt.axis("equal")
        plt.show()

        # ------------------------------------------------
        # Figure 3: Discrete candidates overlaid on analytical distribution
        # ------------------------------------------------

        plt.figure(figsize=(8, 6))

        contour = plt.contourf(
            U,
            V,
            P,
            levels=30,
            cmap="viridis"
        )

        plt.colorbar(
            contour,
            label="Probability density p(u,v)"
        )

        plt.scatter(
            u_values,
            v_values,
            c=W,
            cmap="plasma",
            edgecolors="black",
            s=100,
            label="Candidate positions"
        )

        plt.scatter(
            0,
            0,
            color="red",
            marker="x",
            s=150,
            label="True position"
        )

        plt.scatter(
            u_bar,
            v_bar,
            color="white",
            edgecolors="black",
            marker="*",
            s=200,
            label="Weighted mean position"
        )

        plt.xlabel("East/West position error u (km)")
        plt.ylabel("North/South position error v (km)")
        plt.title(f"MCA Distribution and Candidates - Heading {heading}°")

        plt.legend()
        plt.axis("equal")
        plt.show()

    # ------------------------------------------------
    # Figure 4: Compare position uncertainty across headings
    # ------------------------------------------------

    headings = list(results.keys())

    sigma_u_values = [
        results[heading]["sigma_u"]
        for heading in headings
    ]

    sigma_v_values = [
        results[heading]["sigma_v"]
        for heading in headings
    ]

    x = np.arange(len(headings))
    width = 0.35

    plt.figure(figsize=(8, 6))

    plt.bar(
        x - width / 2,
        sigma_u_values,
        width,
        label="Longitude uncertainty (sigma_u)"
    )

    plt.bar(
        x + width / 2,
        sigma_v_values,
        width,
        label="Latitude uncertainty (sigma_v)"
    )

    plt.xticks(
        x,
        [f"{heading}°" for heading in headings]
    )

    plt.ylabel("Position uncertainty (km)")
    plt.xlabel("Trajectory heading")
    plt.title("MCA Position Uncertainty Across Headings")

    plt.legend()
    plt.grid(axis="y")
    plt.show()

    # ------------------------------------------------
    # Figure 5: Probability of successful matching across headings
    # ------------------------------------------------

    headings = list(results.keys())

    success_probabilities = [
        results[heading]["probability_of_success"]
        for heading in headings
    ]

    plt.figure(figsize=(8, 6))

    plt.bar(
        x,
        success_probabilities,
        width=0.5,
        label="Probability of successful matching"
    )

    plt.xticks(
        x,
        [f"{heading}°" for heading in headings]
    )

    plt.xlabel("Trajectory heading")
    plt.ylabel("Probability of successful matching")
    plt.title("MCA Probability of Successful Matching Across Headings")

    plt.ylim(0, 1)
    plt.legend()
    plt.grid(axis="y")
    plt.show()


if __name__ == "__main__":
    main()