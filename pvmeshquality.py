import numpy as np
import pyvista as pv
import dolfinx as dfx

DFX_TO_PV_CELLTYPE = {
    dfx.mesh.basix.CellType.point:         (pv.CellType.VERTEX,     np.int8(-1)),
    dfx.mesh.basix.CellType.interval:      (pv.CellType.LINE,       np.int8( 1)),
    dfx.mesh.basix.CellType.triangle:      (pv.CellType.TRIANGLE,   np.int8( 1)),
    dfx.mesh.basix.CellType.quadrilateral: (pv.CellType.QUAD,       np.int8( 1)),
    dfx.mesh.basix.CellType.tetrahedron:   (pv.CellType.TETRA,      np.int8( 1)),
    dfx.mesh.basix.CellType.pyramid:       (pv.CellType.PYRAMID,    np.int8( 1)),
    dfx.mesh.basix.CellType.prism:         (pv.CellType.WEDGE,      np.int8( 1)),
    dfx.mesh.basix.CellType.hexahedron:    (pv.CellType.HEXAHEDRON, np.int8( 1)),
}

class MeshQuality:

    def __init__(self, quality_measure: str = "scaled_jacobian", mesh: dfx.mesh.Mesh | None = None, fspace: dfx.fem.FunctionSpace | None = None):
        # Note, scaled Jacobian for triangles can never be negative, due to the implementation, 
        # https://github.com/sandialabs/verdict/blob/master/V_TriMetric.cpp#L601

        self.quality_measure = quality_measure
        self.fspace = fspace
        self.mesh = mesh

        assert mesh is not None or fspace is not None, "One of mesh or fspace must be provided."

        if isinstance(fspace, dfx.fem.FunctionSpace):
            assert mesh is None or mesh == fspace.mesh, "If both mesh and fspace are provided, they must be consistent."
            assert len(fspace.value_shape) == 1, "Only vector-valued function spaces are supported."
            assert fspace.ufl_element().degree == 1, "Only CG1 function spaces are supported."
            self._val_dim: int = fspace.value_shape[0]
            self._geo_dim: int = fspace.mesh.geometry.dim

            self.grid = pv.UnstructuredGrid(*dfx.plot.vtk_mesh(fspace))
            
            self._base_orientation = 1.0
            self._base_orientation = np.sign(self.__call__())

        else:
            top, celltype, geometry = dfx.plot.vtk_mesh(mesh)

            mesh_celltype = mesh.basix_cell()
            assert mesh_celltype in DFX_TO_PV_CELLTYPE, f"Unsupported cell type {mesh_celltype}."
            assert mesh_celltype not in (dfx.mesh.basix.CellType.point, 
                                       dfx.mesh.basix.CellType.interval), "Meshes of point or interval cells are not supported."

            celltype_pv = np.full(celltype.shape, DFX_TO_PV_CELLTYPE[mesh_celltype][0])


            self.grid = pv.UnstructuredGrid(top, celltype_pv, geometry)

            self._base_orientation = 1.0
            self._base_orientation = np.sign(self.__call__())

        return
    
    def __call__(self, u: dfx.fem.Function | np.ndarray | None = None) -> np.ndarray:
        """
        Compute the mesh quality of `self.mesh` deformed by u. If `np.ndarray`- inputs are used,
        these should be in the ordering given by uh.x.array.reshape(-1,d) for uh a d-dimensional CG1 function.
        If `u` is `None`, the undeformed mesh quality is returned.

        Args:
            u (dfx.fem.Function | np.ndarray): Function to deform mesh by.
        Returns:
            np.ndarray: The mesh quality of all cells in deformed mesh.
        """

        if u is not None:
            assert isinstance(self.fspace, dfx.fem.FunctionSpace), "fspace must be a FunctionSpace to use u != None."

            if isinstance(u, dfx.fem.Function):
                uh: np.ndarray = u.x.array.reshape(-1, self._val_dim)
            elif isinstance(u, np.ndarray):
                uh: np.ndarray = u
            else:
                raise ValueError(f"Invalid type {type(u)} for u.")
            
            if self._val_dim == 2:
                uh = np.concatenate( (uh, np.zeros_like(uh[:,[0]], dtype=np.float64)) , axis=1)
            
            self.grid["uh"] = uh

            warped = self.grid.warp_by_vector("uh")
            quality = warped.cell_quality(quality_measure=self.quality_measure)
            return np.copy(quality.cell_data[self.quality_measure]) * self._base_orientation
        
        else:
            warped = self.grid
            quality = warped.cell_quality(quality_measure=self.quality_measure)
            return np.copy(quality.cell_data[self.quality_measure]) * self._base_orientation
        

def main():
    import numpy as np
    import dolfinx as dfx
    import matplotlib.pyplot as plt
    import matplotlib as mpl
    import matplotlib.collections as mpc

    from mpi4py.MPI import COMM_WORLD as comm

    cell_types = [
        dfx.mesh.CellType.triangle,
        dfx.mesh.CellType.quadrilateral,
    ]
    N = 10


    # ------------ Test with triangles and a deformed mesh. ------------

    mesh = dfx.mesh.create_unit_square(comm, N, N,
                                    cell_type=cell_types[0])

    x0, y0 = mesh.geometry.x[:, 0] * 1.0, mesh.geometry.x[:, 1] * 1.0

    k = 0.1
    eps = 1e-6
    mesh.geometry.x[:, 0] = x0 + k * np.cos(np.pi * x0) * np.where(x0 > 0.0 + eps, 1.0, 0.0) * np.where(x0 < 1.0 - eps, 1.0, 0.0)
    mesh.geometry.x[:, 1] = y0**0.5
    
    tdim = mesh.topology.dim
    fdim = tdim - 1

    mesh.topology.create_connectivity(fdim, tdim)

    V = dfx.fem.functionspace(mesh, ("CG", 1))

    verts = V.tabulate_dof_coordinates()[:,:2]
    cells = V.dofmap.list


    PVMeshQuality = MeshQuality(quality_measure="scaled_jacobian", mesh=mesh)
    mq = PVMeshQuality()
    print(f"Triangles: {mq.min() = :.2e}, {mq.max() = :.2e}, {np.mean(mq) = :.2e}, {np.std(mq) = :.2e}")

    COLOR = True
    coloring = plt.get_cmap("viridis").reversed()(mq / mq.max()) if COLOR else None
    cmap = mpl.cm.viridis.reversed()
    norm = mpl.colors.Normalize(vmin=min(0.0, mq.min()), vmax=max(1.0, mq.max()))
    
    kws = {"figsize": (8,4)}
    fig, ax = plt.subplots(**kws)
    collection = mpc.PolyCollection(verts[cells], facecolors=coloring, edgecolors="black", linewidths=0.5, closed=True, alpha=1.0)
    ax.add_collection(collection)
    fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax)
    ax.autoscale()


    # ------------ Test with quadrilaterals and mesh moved by a function ------------
    mesh = dfx.mesh.create_unit_square(comm, N, N,
                                    cell_type=cell_types[1])
    x0, y0 = mesh.geometry.x[:, 0] * 1.0, mesh.geometry.x[:, 1] * 1.0

    k = 0.1
    eps = 1e-6

    tdim = mesh.topology.dim
    fdim = tdim - 1
    mesh.topology.create_connectivity(fdim, tdim)


    V2 = dfx.fem.functionspace(mesh, ("CG", 1))

    VV2 = dfx.fem.functionspace(mesh, ("CG", 1, (2, )))
    PVMeshQuality2 = MeshQuality(quality_measure="scaled_jacobian", fspace=VV2)

    u2 = dfx.fem.Function(VV2)
    u2.sub(0).interpolate(lambda x: k * np.cos(np.pi * x[0]) * np.sin(np.pi * x[1]) * 
                          np.where(x[0] > 0.0 + eps, 1.0, 0.0) * np.where(x[0] < 1.0 - eps, 1.0, 0.0))
    u2.sub(1).interpolate(lambda x: -x[1] + np.abs(x[1])**0.5)

    mq2 = PVMeshQuality2(u2)

    print(f"Quadrilaterals, deformed by function: {mq2.min() = :.2e}, {mq2.max() = :.2e}, {np.mean(mq2) = :.2e}, {np.std(mq2) = :.2e}")


    verts = V2.tabulate_dof_coordinates()[:,:2]
    verts[:,0] += u2.x.array[0::2]
    verts[:,1] += u2.x.array[1::2]
    cells = V2.dofmap.list[:,[0,1,3,2]]  # reorder to match mpl ordering

    COLOR = True
    coloring = plt.get_cmap("viridis").reversed()(mq2 / mq2.max()) if COLOR else None
    cmap = mpl.cm.viridis.reversed()
    norm = mpl.colors.Normalize(vmin=min(0.0, mq2.min()), vmax=max(1.0, mq2.max()))

    kws = {"figsize": (8,4)}
    fig, ax = plt.subplots(**kws)
    collection = mpc.PolyCollection(verts[cells], facecolors=coloring, edgecolors="black", linewidths=0.5, closed=True, alpha=1.0)
    ax.add_collection(collection)
    fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax)
    ax.autoscale()

    # ------------ Test with quadrilaterals and mesh moved by numpy array ------------
    mesh = dfx.mesh.create_unit_square(comm, N, N,
                                    cell_type=cell_types[1])
    x0, y0 = mesh.geometry.x[:, 0] * 1.0, mesh.geometry.x[:, 1] * 1.0

    k = 0.1
    eps = 1e-6

    tdim = mesh.topology.dim
    fdim = tdim - 1
    mesh.topology.create_connectivity(fdim, tdim)


    V2 = dfx.fem.functionspace(mesh, ("CG", 1))

    VV2 = dfx.fem.functionspace(mesh, ("CG", 1, (2, )))
    PVMeshQuality2 = MeshQuality(quality_measure="scaled_jacobian", fspace=VV2)

    u2 = dfx.fem.Function(VV2)
    u2.sub(0).interpolate(lambda x: k * np.cos(np.pi * x[0]) * np.sin(np.pi * x[1]) * 
                          np.where(x[0] > 0.0 + eps, 1.0, 0.0) * np.where(x[0] < 1.0 - eps, 1.0, 0.0))
    u2.sub(1).interpolate(lambda x: -x[1] + np.abs(x[1])**0.5)

    mq2 = PVMeshQuality2(u2.x.array.reshape(-1,2))

    print(f"Quadrilaterals, deformed by np array: {mq2.min() = :.2e}, {mq2.max() = :.2e}, {np.mean(mq2) = :.2e}, {np.std(mq2) = :.2e}")


    verts = V2.tabulate_dof_coordinates()[:,:2]
    verts[:,0] += u2.x.array[0::2]
    verts[:,1] += u2.x.array[1::2]
    cells = V2.dofmap.list[:,[0,1,3,2]]  # reorder to match mpl ordering

    COLOR = True
    coloring = plt.get_cmap("viridis").reversed()(mq2 / mq2.max()) if COLOR else None
    cmap = mpl.cm.viridis.reversed()
    norm = mpl.colors.Normalize(vmin=min(0.0, mq2.min()), vmax=max(1.0, mq2.max()))

    kws = {"figsize": (8,4)}
    fig, ax = plt.subplots(**kws)
    collection = mpc.PolyCollection(verts[cells], facecolors=coloring, edgecolors="black", linewidths=0.5, closed=True, alpha=1.0)
    ax.add_collection(collection)
    fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax)
    ax.autoscale()


    # ------------ With triangles and a deformed mesh, highlight lowest quality cell. ------------

    mesh = dfx.mesh.create_unit_square(comm, N, N,
                                    cell_type=cell_types[0])

    x0, y0 = mesh.geometry.x[:, 0] * 1.0, mesh.geometry.x[:, 1] * 1.0

    k = 0.1
    eps = 1e-6
    mesh.geometry.x[:, 0] = x0 + k * np.cos(np.pi * x0) * np.where(x0 > 0.0 + eps, 1.0, 0.0) * np.where(x0 < 1.0 - eps, 1.0, 0.0)
    mesh.geometry.x[:, 1] = y0**0.5
    
    tdim = mesh.topology.dim
    fdim = tdim - 1

    mesh.topology.create_connectivity(fdim, tdim)

    V = dfx.fem.functionspace(mesh, ("CG", 1))

    verts = V.tabulate_dof_coordinates()[:,:2]
    cells = V.dofmap.list


    PVMeshQuality = MeshQuality(quality_measure="scaled_jacobian", mesh=mesh)
    mq = PVMeshQuality()
    min_cell = np.argmin(mq)

    min_cell_verts = mesh.geometry.dofmap[min_cell]
    min_cell_coords = mesh.geometry.x[min_cell_verts]


    COLOR = True
    coloring = plt.get_cmap("viridis").reversed()(mq / mq.max()) if COLOR else None
    cmap = mpl.cm.viridis.reversed()
    norm = mpl.colors.Normalize(vmin=min(0.0, mq.min()), vmax=max(1.0, mq.max()))
    
    kws = {"figsize": (8,4)}
    fig, ax = plt.subplots(**kws)
    collection = mpc.PolyCollection(verts[cells], facecolors=coloring, edgecolors="black", linewidths=0.5, closed=True, alpha=1.0)
    ax.add_collection(collection)
    fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax)
    ax.plot(min_cell_coords[[0,1,2,0], 0], min_cell_coords[[0,1,2,0], 1], 'r-', label="Lowest quality cell")
    ax.legend(loc="upper left")
    ax.autoscale()


    plt.show()

    return

if __name__ == "__main__":
    main()
