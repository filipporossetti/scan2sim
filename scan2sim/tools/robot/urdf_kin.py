"""Forward and inverse kinematics straight from a URDF, numpy only.

Enough for scripted manipulation: parse the tree once, then
  fk(q)                       -> {link: 4x4 in the base frame}
  ik(targets, q0, active)     -> q reaching every target at once

A target is a link, a point fixed to it (offset in the link frame) and a pose in the base
frame; orientation can be given as a full rotation or as just some of the link's axes
(e.g. "the fingers point along world +x"), which leaves the rest free for the solver.
The solve is damped least squares on the stacked position/axis errors, joints clamped
to their URDF limits at every step. Mimic joints follow their leader.

q is a dict {joint name: value}; joints not in it are at 0.
"""
import xml.etree.ElementTree as ET
import numpy as np


def rot_rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def rot_axis(axis, a):
    k = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def tf(R=None, p=None):
    T = np.eye(4)
    if R is not None:
        T[:3, :3] = R
    if p is not None:
        T[:3, 3] = p
    return T


def _vec(s, default="0 0 0"):
    return np.array([float(v) for v in (s or default).split()])


class Joint:
    __slots__ = ("name", "type", "parent", "child", "origin", "axis", "lower", "upper", "mimic")


class URDF:
    def __init__(self, path):
        root = ET.parse(path).getroot()
        self.path = path
        self.links = [l.get("name") for l in root.findall("link")]
        self.joints = {}
        for j in root.findall("joint"):
            J = Joint()
            J.name, J.type = j.get("name"), j.get("type")
            J.parent, J.child = j.find("parent").get("link"), j.find("child").get("link")
            o = j.find("origin")
            J.origin = tf(rot_rpy(*_vec(o.get("rpy") if o is not None else None)),
                          _vec(o.get("xyz") if o is not None else None))
            a = j.find("axis")
            J.axis = _vec(a.get("xyz") if a is not None else None, "1 0 0")
            lim = j.find("limit")
            J.lower = float(lim.get("lower", -np.pi)) if lim is not None else -np.pi
            J.upper = float(lim.get("upper", np.pi)) if lim is not None else np.pi
            m = j.find("mimic")
            J.mimic = (m.get("joint"), float(m.get("multiplier", 1)), float(m.get("offset", 0))) \
                if m is not None else None
            self.joints[J.name] = J
        self.by_child = {J.child: J for J in self.joints.values()}
        children = set(self.by_child)
        roots = [l for l in self.links if l not in children]
        assert len(roots) == 1, f"URDF with {len(roots)} roots: {roots}"
        self.root = roots[0]
        # topological order of joints
        kids = {}
        for J in self.joints.values():
            kids.setdefault(J.parent, []).append(J)
        self.order, stack = [], [self.root]
        while stack:
            l = stack.pop()
            for J in kids.get(l, []):
                self.order.append(J)
                stack.append(J.child)

    def moving(self):
        return [J.name for J in self.order if J.type in ("revolute", "continuous", "prismatic")]

    def value(self, q, name):
        J = self.joints[name]
        if J.mimic:
            lead, mul, off = J.mimic
            return mul * self.value(q, lead) + off
        return q.get(name, 0.0)

    def fk(self, q, base=None):
        T = {self.root: np.eye(4)}
        for J in self.order:
            M = T[J.parent] @ J.origin
            if J.type in ("revolute", "continuous"):
                M = M @ tf(rot_axis(J.axis, self.value(q, J.name)))
            elif J.type == "prismatic":
                M = M @ tf(p=J.axis / np.linalg.norm(J.axis) * self.value(q, J.name))
            T[J.child] = M
        if base is not None:
            T = {k: base @ v for k, v in T.items()}
        return T

    def chain(self, link):
        """Joints from the root to `link`, root first."""
        out = []
        while link in self.by_child:
            J = self.by_child[link]
            out.append(J.name)
            link = J.parent
        return out[::-1]

    def clamp(self, q):
        for n in list(q):
            J = self.joints[n]
            if J.type != "continuous":
                q[n] = float(np.clip(q[n], J.lower, J.upper))
        return q

    # ---------------------------------------------------------------- IK
    def _residual(self, q, targets, base, active, jac=True):
        """Stacked errors (target - current) and their Jacobian d(current)/dq over `active`.
        A revolute joint turns a point p about its axis a through its origin o, so
        dp/dq = a x (p - o) and a body-fixed direction v gets dv/dq = a x v. The joint's axis
        and origin are read off its child frame (the rotation is about that frame's own axis).
        Mimic joints inside a chain are not handled (none in an arm)."""
        T = self.fk(q, base)
        col = {n: k for k, n in enumerate(active)}
        err, rows = [], []
        for t in targets:
            M = T[t["link"]]
            chain = []
            for n in self.chain(t["link"]):
                if n in col:
                    J_ = self.joints[n]
                    Mj = T[J_.child]
                    chain.append((col[n], Mj, Mj[:3, :3] @ (J_.axis / np.linalg.norm(J_.axis))))
            if "pos" in t:
                w = t.get("wp", 1.0)
                p = M[:3, :3] @ t.get("offset", np.zeros(3)) + M[:3, 3]
                err.append(w * (np.asarray(t["pos"]) - p))
                J = np.zeros((3, len(active)))
                for k, Mj, ax in chain:
                    J[:, k] = w * np.cross(ax, p - Mj[:3, 3])
                rows.append(J)
            for ax_local, ax_world in t.get("axes", []):
                w = t.get("wr", 0.3)
                v = M[:3, :3] @ np.asarray(ax_local, float)
                err.append(w * (np.asarray(ax_world, float) - v))
                J = np.zeros((3, len(active)))
                for k, Mj, ax in chain:
                    J[:, k] = w * np.cross(ax, v)
                rows.append(J)
        return np.concatenate(err), np.vstack(rows)

    def ik(self, targets, q0, active, base=None, iters=300, damping=1e-2, tol=1e-4, rest=None, w_rest=0.02):
        """targets: list of dicts {link, offset?, pos?, axes? [(local, world)], wp?, wr?}.
        rest/w_rest: a weak pull toward a posture, so redundant arms stay natural.
        Returns (q, errors) with the errors stacked per target as pos (3) then each axis (3),
        weighted."""
        q = dict(q0)
        self.clamp(q)
        rest = rest or {}
        for it in range(iters):
            e, J = self._residual(q, targets, base, active)
            if rest:
                e = np.concatenate([e, w_rest * np.array([rest.get(n, 0.0) - q.get(n, 0.0) for n in active])])
                J = np.vstack([J, w_rest * np.eye(len(active))])
            if np.linalg.norm(e) < tol:
                break
            # A joint on its limit whose step points further out is taken out of the solve,
            # and the step re-solved without it: clamping alone leaves the solver pushing
            # into the stop forever, and the joints that could do the job instead never move.
            free = np.ones(len(active), bool)
            for _ in range(len(active)):
                Jf = J * free
                dq = Jf.T @ np.linalg.solve(Jf @ Jf.T + damping ** 2 * np.eye(len(e)), e)
                stuck = [k for k, n in enumerate(active) if free[k] and (
                    (dq[k] < 0 and q.get(n, 0.0) <= self.joints[n].lower + 1e-6) or
                    (dq[k] > 0 and q.get(n, 0.0) >= self.joints[n].upper - 1e-6))]
                if not stuck:
                    break
                free[stuck] = False
            step = np.clip(dq, -0.2, 0.2)
            for k, n in enumerate(active):
                q[n] = q.get(n, 0.0) + step[k]
            self.clamp(q)
        return q, self._residual(q, targets, base, active)[0]
