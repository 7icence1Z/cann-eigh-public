import foundation, { configureRoutingRuntime } from './js/foundation.js';
import { createGroupPages } from './js/pages/group.js';
import { createMePages } from './js/pages/me.js';
import { createAuthPages } from './js/pages/auth.js';
import { createAdminPages } from './js/pages/admin.js';
import { createGroupAdminPages } from './js/pages/group-admin.js';
import { createProblemPages } from './js/pages/problem.js';
import { createOpenPages } from './js/pages/open.js';
import { createContestScreenPages } from './js/pages/contest-screen.js';
import { createContestRegistrationPages } from './js/pages/contest-registration.js';
import { loadUserAgreementHtml } from './js/services/user-agreement.js';
import { resetContestDeadlineRemindDedupe } from './js/services/contest-deadline-remind.js';

const {
  app,
  state,
  bindFixedDateInputs,
  normalizePath,
  stripAppBasePath,
  withAppBasePath,
  matchRoute,
  navTo,
  preferredProblemToken,
  problemSubmissionPath,
  hashPath,
  escapeHtml,
  fmtDate,
  topActive,
  shellDefault,
  profileAvatar,
  pagination,
  isWebsiteAdminLocal,
  ensureAuthedUserPage,
  renderFrontPager,
  bindFrontPagerControls,
  convertLegacyHashHref,
  rewriteProjectLinks,
  statusPill,
  bindMathTypeset,
  showToast,
  api,
  checkAuthSession,
  resolveGroupByToken,
  resolveContestByToken,
  resolveProblemByToken,
  getUserByObjectId,
  getPublicGroupCached,
  bindCommonHeader,
  clearAllBodyModalLocks
} = foundation;

let disposeCurrentPage = null;

const {
  renderGroups,
  renderGroupOverview,
  renderGroupProblems,
  renderGroupContests,
  renderGroupContestDetail,
  renderGroupCustomModule
} = createGroupPages();

const {
  renderMeHome,
  renderMeSubmissions,
  renderMeGroups,
  renderMeSettings,
  renderMeMessages
} = createMePages();

const {
  renderAuthRegisterEntry,
  renderAuthGitCodeCallback,
  renderAuthHuaweiCallback,
  renderAuthRegisterPhone,
  renderAuthRegisterEmail,
  renderAuthForgetPassword,
  renderAuthLogin
} = createAuthPages();

const {
  adminGuard,
  renderAdminGroups,
  renderAdminSubmissions,
  renderAdminStats,
  renderAdminOperators,
  renderAdminJudgeMachines,
  renderAdminProblemBank
} = createAdminPages();

const {
  renderGroupAdminContests,
  renderGroupAdminContestDetail,
  renderContestAdminContestDetail,
  renderGroupAdminOngoing,
  renderGroupAdminMembers,
  renderGroupAdminSettings,
  renderGroupAdminCustomModule,
  renderGroupAdminProblemBank
} = createGroupAdminPages({ resolvePublicGroupOrGuard });

const {
  renderProblemDetail,
  renderProblemEditor,
  renderProblemTheory,
  renderSubmissionDetail
} = createProblemPages();

const {
  renderOpenProblems,
  renderOpenContests,
  renderContestDetail
} = createOpenPages();

const {
  renderContestScreen
} = createContestScreenPages();

const { renderContestRegistration, renderContestRegistrationAdmin } = createContestRegistrationPages();

const ROUTES = [
  { pattern: '/contest/:contestId/registration/admin', render: renderContestRegistrationAdmin },
  { pattern: '/contest/:contestId/registration', render: renderContestRegistration },
  { pattern: '/home', render: renderOpenProblems },
  { pattern: '/problems', render: renderOpenProblems },
  { pattern: '/contests', render: renderOpenContests },
  { pattern: '/status', render: renderGlobalStatus },
  { pattern: '/contest/:contestId/screen', render: renderContestScreen },
  { pattern: '/contest/:contestId', render: renderContestDetail },
  { pattern: '/problem/:problemId', render: renderProblemDetail },
  { pattern: '/problem/:problemId/editor', render: renderProblemEditor },
  { pattern: '/submission/:submissionId', render: renderSubmissionDetail },
  { pattern: '/user/:id', render: renderPublicUserProfile },
  { pattern: '/groups', render: renderGroups },
  { pattern: '/groups/create', render: renderGroups },
  { pattern: '/group/:groupId', render: renderGroupOverview },
  { pattern: '/group/:groupId/problems', render: renderGroupProblems },
  { pattern: '/group/:groupId/contests', render: renderGroupContests },
  { pattern: '/group/:groupId/contest/:contestId', render: renderGroupContestDetail },
  { pattern: '/group/:groupId/custom-module', render: renderGroupCustomModule },
  { pattern: '/me', render: renderMeHome },
  { pattern: '/me/submissions', render: renderMeSubmissions },
  { pattern: '/me/groups', render: renderMeGroups },
  { pattern: '/me/settings', render: renderMeSettings },
  { pattern: '/me/messages', render: renderMeMessages },
  { pattern: '/admin/groups', render: renderAdminGroups },
  { pattern: '/admin/open-problems', render: renderAdminOpenProblems },
  { pattern: '/admin/open-contests', render: renderAdminOpenContests },
  { pattern: '/admin/open-contest/:contestId', render: renderAdminOpenContestDetail },
  { pattern: '/contest-admin/:contestId', render: renderContestAdminContestDetail },
  { pattern: '/admin/submissions', render: renderAdminSubmissions },
  { pattern: '/admin/stats', render: renderAdminStats },
  { pattern: '/admin/operators', render: renderAdminOperators },
  { pattern: '/admin/judge-machines', render: renderAdminJudgeMachines },
  { pattern: '/admin/problem-bank', render: renderAdminProblemBank },
  { pattern: '/group-admin/:groupId/contests', render: renderGroupAdminContests },
  { pattern: '/group-admin/:groupId/contest/:contestId', render: renderGroupAdminContestDetail },
  { pattern: '/group-admin/:groupId/ongoing', render: renderGroupAdminOngoing },
  { pattern: '/group-admin/:groupId/problem-bank', render: renderGroupAdminProblemBank },
  { pattern: '/group-admin/:groupId/members', render: renderGroupAdminMembers },
  { pattern: '/group-admin/:groupId/settings', render: renderGroupAdminSettings },
  { pattern: '/group-admin/:groupId/custom-module', render: renderGroupAdminCustomModule },
  { pattern: '/auth/login', render: renderAuthLogin },
  { pattern: '/auth/register', render: renderAuthRegisterEntry },
  { pattern: '/auth/register-phone', render: renderAuthRegisterPhone },
  { pattern: '/auth/register-email', render: renderAuthRegisterEmail },
  { pattern: '/auth/gitcode/callback', render: renderAuthGitCodeCallback },
  { pattern: '/auth/huawei/callback', render: renderAuthHuaweiCallback },
  { pattern: '/auth/forget-password', render: renderAuthForgetPassword },
  { pattern: '/user-agreement', render: renderUserAgreement },
  { pattern: '/public/:contestName/ranking', render: renderPublicContestRanking },
  { pattern: '/public/:contestName/status', render: renderPublicContestStatus },
  { pattern: '/public/:contestName/scoring-rules', render: renderPublicContestScoringRules },
  { pattern: '/public/:contestName/:problemName/submission/:id', render: renderPublicContestProblemSubmission },
  { pattern: '/public/:contestName/:problemName/submit', render: renderPublicContestProblemSubmit },
  { pattern: '/public/:contestName/:problemName/ranking', render: renderPublicContestProblemRanking },
  { pattern: '/public/:contestName/:problemName', render: renderPublicContestProblem },
  { pattern: '/public/:contestName', render: renderPublicContestHome },
  { pattern: '/:groupName/admin/contests/new', render: renderGroupAdminCreateContestSlug },
  { pattern: '/:groupName/admin/contests/:contestName/edit/:problemName', render: renderGroupAdminEditContestProblemSlug },
  { pattern: '/:groupName/admin/contests/:contestName/add', render: renderGroupAdminAddContestProblemSlug },
  { pattern: '/:groupName/admin/contests/:contestName/problems', render: renderGroupAdminContestProblemsSlug },
  { pattern: '/:groupName/admin/contests/:contestName', render: renderGroupAdminContestSlug },
  { pattern: '/:groupName/admin/:section', render: renderGroupAdminSectionSlug },
  { pattern: '/:groupName/admin', render: renderGroupAdminSlug },
  { pattern: '/:groupName/problems', render: renderGroupProblemsSlug },
  { pattern: '/:groupName/contests', render: renderGroupContestsSlug },
  { pattern: '/:groupName/custom-module', render: renderGroupCustomModuleSlug },
  { pattern: '/:groupName/:contestName/ranking', render: renderContestRankingSlug },
  { pattern: '/:groupName/:contestName/status', render: renderContestStatusSlug },
  { pattern: '/:groupName/:contestName/scoring-rules', render: renderContestScoringRulesSlug },
  { pattern: '/:groupName/:contestName/:problemName/submission/:id', render: renderContestProblemSubmissionSlug },
  { pattern: '/:groupName/:contestName/:problemName/submit', render: renderContestProblemSubmitSlug },
  { pattern: '/:groupName/:contestName/:problemName/ranking', render: renderContestProblemRankingSlug },
  { pattern: '/:groupName/:contestName/:problemName', render: renderContestProblemSlug },
  { pattern: '/:groupName/:contestName', render: renderContestHomeSlug },
  { pattern: '/:groupName', render: renderGroupHomeSlug }
];

configureRoutingRuntime({ routes: ROUTES, render });

window.addEventListener('cannjudge:session-expired', () => {
  const route = parseLocationRoute();
  const returnUrl = route.path.startsWith('/auth/')
    ? undefined
    : `${route.path}${location.search || ''}`;
  navTo('/auth/login', returnUrl ? { returnUrl } : undefined, { replace: true });
  showToast('登录状态已失效，请重新登录', 'warning', 6000);
});

function checkSessionWhenActive() {
  if (state.user && !document.hidden) void checkAuthSession();
}
window.addEventListener('focus', checkSessionWhenActive);
document.addEventListener('visibilitychange', checkSessionWhenActive);

window.addEventListener('popstate', () => {
  render();
});

window.addEventListener('hashchange', () => {
  const legacyHref = convertLegacyHashHref(location.hash);
  if (location.hash && legacyHref && legacyHref !== location.hash) {
    history.replaceState(null, '', legacyHref);
  }
  render();
});

window.addEventListener('DOMContentLoaded', async () => {
  const legacyHref = convertLegacyHashHref(location.hash);
  if (location.hash && legacyHref && legacyHref !== location.hash) {
    history.replaceState(null, '', legacyHref);
  } else if (!location.hash && stripAppBasePath(location.pathname || '/') === '/') {
    history.replaceState(null, '', withAppBasePath('/home'));
  }
  // 先渲染首屏（不再被会话校验的网络请求阻塞）；会话失效由 checkAuthSession 派发
  // cannjudge:session-expired 事件统一处理（见文件顶部监听）
  setInterval(checkSessionWhenActive, 60_000);
  render();
  void checkAuthSession();
});

function parseLocationRoute() {
  const legacyHref = location.hash ? convertLegacyHashHref(location.hash) : '';
  if (legacyHref && legacyHref !== location.hash) {
    const parsed = new URL(legacyHref, window.location.origin);
    const routePath = stripAppBasePath(parsed.pathname || '/home');
    return {
      path: routePath,
      query: Object.fromEntries(parsed.searchParams),
      canonicalHref: `${withAppBasePath(routePath || '/home')}${parsed.search || ''}`
    };
  }

  const pathname = stripAppBasePath(location.pathname || '/');
  const path = pathname === '/' ? '/home' : pathname;
  const search = location.search || '';
  return {
    path,
    query: Object.fromEntries(new URLSearchParams(search)),
    canonicalHref: `${withAppBasePath(path)}${search}`
  };
}

let lastParticipantContestKey;

async function render() {
  const token = ++state.routeToken;
  const route = parseLocationRoute();
  const currentHref = `${normalizePath(location.pathname || '/')}${location.search || ''}`;
  if (route.canonicalHref && route.canonicalHref !== currentHref) {
    history.replaceState(null, '', route.canonicalHref);
  }
  const target = matchRoute(route.path);

  if (!target) {
    history.replaceState(null, '', withAppBasePath('/home'));
    render();
    return;
  }

  // 赛事截止提醒去重边界：
  // - 同一"参赛赛事页"内切页签/翻排行榜/刷新 → 不重弹；
  // - 换到另一个赛事、或离开赛事上下文（到首页/其它页面）后重进 → 会弹；
  // - 进/出"该赛事的管理页"（不同路由、同一赛事）→ 视为同赛事，不重置。
  const remindParams = target.params || {};
  const remindPath = route.path || '';
  const isAdminContestPath = remindPath.startsWith('/contest-admin/') || remindPath.startsWith('/group-admin/');
  const participantContestKey = remindParams.contestName
    ? `${remindParams.groupName || 'public'}/${remindParams.contestName}`
    : (remindParams.contestId && !isAdminContestPath ? `contest/${remindParams.contestId}` : null);
  if (participantContestKey) {
    if (lastParticipantContestKey !== undefined && lastParticipantContestKey !== participantContestKey) {
      resetContestDeadlineRemindDedupe();
    }
    lastParticipantContestKey = participantContestKey;
  } else if (!isAdminContestPath) {
    if (lastParticipantContestKey !== undefined) {
      resetContestDeadlineRemindDedupe();
      lastParticipantContestKey = undefined;
    }
  }

  document.querySelectorAll('.gitcode-dynamic-popup, .contest-deadline-remind-mask, .cannlab-confirm-mask').forEach(el => el.remove());
  clearAllBodyModalLocks();
  if (disposeCurrentPage) {
    try {
      disposeCurrentPage();
    } catch (error) {
      console.warn('[page] cleanup failed', error);
    }
    disposeCurrentPage = null;
  }
  const loadingTimer = setTimeout(() => {
    if (token !== state.routeToken) return;
    app.innerHTML = '<div class="page"><div class="page-main"><div class="card section">加载中…</div></div></div>';
  }, 150);

  try {
    const payload = await target.render({
      path: route.path,
      query: route.query,
      params: target.params
    });

    if (token !== state.routeToken) {
      clearTimeout(loadingTimer);
      return;
    }

    clearTimeout(loadingTimer);
    app.innerHTML = payload.html;
    bindCommonHeader();

    if (typeof payload.bind === 'function') {
      const cleanup = await payload.bind();
      if (token !== state.routeToken) {
        if (typeof cleanup === 'function') cleanup();
        return;
      }
      disposeCurrentPage = typeof cleanup === 'function' ? cleanup : null;
    }
    bindFrontPagerControls();
    rewriteProjectLinks();
    bindFixedDateInputs();
    bindMathTypeset();
  } catch (error) {
    console.error(error);
    clearTimeout(loadingTimer);
    if (token !== state.routeToken) {
      return;
    }
    app.innerHTML = shellDefault(
      `<div class="page-main"><div class="card section"><h3 class="section-title">页面加载失败</h3><p class="section-sub">${escapeHtml(
        error.message || '未知错误'
      )}</p></div></div>`,
      {
        top: topActive(route.path)
      }
    );
    bindCommonHeader();
    rewriteProjectLinks();
  }
}

async function resolveGroupContestTokens(groupName, contestName) {
  const group = await resolveGroupByToken(groupName);
  if (!group) throw new Error('group not found');
  const groupId = String(group._id || group.id || '');
  const contest = await resolveContestByToken(groupId, contestName);
  if (!contest) throw new Error('contest not found');
  return { group, groupId, contest, contestId: String(contest._id || contest.id || '') };
}

async function resolveGroupContestProblemTokens(groupName, contestName, problemName) {
  const { group, groupId, contest, contestId } = await resolveGroupContestTokens(groupName, contestName);
  const problem = await resolveProblemByToken(contestId, problemName);
  if (!problem) throw new Error('problem not found');
  const problemId = String(problem._id || problem.id || '');
  return { group, groupId, contest, contestId, problem, problemId };
}

async function resolvePublicContestTokens(contestName) {
  const publicGroup = await getPublicGroupCached();
  if (!publicGroup) throw new Error('public group not found');
  const groupId = String(publicGroup._id || publicGroup.id || '');
  const contest = await resolveContestByToken(groupId, contestName);
  if (!contest) throw new Error('contest not found');
  const contestId = String(contest._id || contest.id || '');
  return { group: publicGroup, groupId, contest, contestId };
}

async function resolvePublicContestProblemTokens(contestName, problemName) {
  const { group, groupId, contest, contestId } = await resolvePublicContestTokens(contestName);
  const problem = await resolveProblemByToken(contestId, problemName);
  if (!problem) throw new Error('problem not found');
  const problemId = String(problem._id || problem.id || '');
  return { group, groupId, contest, contestId, problem, problemId };
}

function renderWithPatchedCtx(renderer, ctx, paramsPatch = {}, queryPatch = {}) {
  return renderer({
    ...ctx,
    params: { ...(ctx.params || {}), ...paramsPatch },
    query: { ...(ctx.query || {}), ...queryPatch }
  });
}

async function renderPublicContestHome(ctx) {
  const { contestId } = await resolvePublicContestTokens(ctx.params.contestName);
  return renderWithPatchedCtx(renderContestDetail, ctx, { contestId });
}

async function renderPublicContestRanking(ctx) {
  const { contestId } = await resolvePublicContestTokens(ctx.params.contestName);
  return renderWithPatchedCtx(renderContestDetail, ctx, { contestId }, { tab: 'rank' });
}

async function renderPublicContestStatus(ctx) {
  const { contestId } = await resolvePublicContestTokens(ctx.params.contestName);
  return renderWithPatchedCtx(renderContestDetail, ctx, { contestId }, { tab: 'submissions' });
}

async function renderPublicContestScoringRules(ctx) {
  const { contestId } = await resolvePublicContestTokens(ctx.params.contestName);
  return renderWithPatchedCtx(renderContestDetail, ctx, { contestId }, { tab: 'scoring-rules' });
}

async function renderPublicContestProblem(ctx) {
  const { groupId, contestId, problem, problemId } = await resolvePublicContestProblemTokens(
    ctx.params.contestName,
    ctx.params.problemName
  );
  const problemToken = preferredProblemToken(problem, contestId);
  state.problemContextCache.set(String(problemId), { groupId, contestId, problemId, problemToken });
  return renderWithPatchedCtx(renderProblemDetail, ctx, { problemId }, { groupId, contestId });
}

async function renderPublicContestProblemSubmit(ctx) {
  const { groupId, contestId, problem, problemId } = await resolvePublicContestProblemTokens(
    ctx.params.contestName,
    ctx.params.problemName
  );
  const problemToken = preferredProblemToken(problem, contestId);
  state.problemContextCache.set(String(problemId), { groupId, contestId, problemId, problemToken });
  const renderer = (problem && problem.code_template === 'theory_question') ? renderProblemTheory : renderProblemEditor;
  return renderWithPatchedCtx(renderer, ctx, { problemId }, { groupId, contestId });
}

async function renderPublicContestProblemRanking(ctx) {
  const { groupId, contestId, problem, problemId } = await resolvePublicContestProblemTokens(
    ctx.params.contestName,
    ctx.params.problemName
  );
  const problemToken = preferredProblemToken(problem, contestId);
  state.problemContextCache.set(String(problemId), { groupId, contestId, problemId, problemToken });
  return renderWithPatchedCtx(renderProblemDetail, ctx, { problemId }, { groupId, contestId, tab: 'rank' });
}

async function renderPublicContestProblemSubmission(ctx) {
  const { groupId, contestId, problem, problemId } = await resolvePublicContestProblemTokens(
    ctx.params.contestName,
    ctx.params.problemName
  );
  const problemToken = preferredProblemToken(problem, contestId);
  state.problemContextCache.set(String(problemId), { groupId, contestId, problemId, problemToken });
  state.submissionContextCache.set(String(ctx.params.id), { groupId, contestId, problemId, problemToken, submissionId: String(ctx.params.id) });
  return renderWithPatchedCtx(
    renderSubmissionDetail,
    ctx,
    { submissionId: ctx.params.id },
    { groupId, contestId, problemId }
  );
}

async function renderGroupHomeSlug(ctx) {
  const group = await resolveGroupByToken(ctx.params.groupName);
  if (!group) throw new Error('group not found');
  return renderWithPatchedCtx(renderGroupOverview, ctx, { groupId: String(group._id || group.id || '') });
}

async function renderGroupProblemsSlug(ctx) {
  const group = await resolveGroupByToken(ctx.params.groupName);
  if (!group) throw new Error('group not found');
  const groupId = String(group._id || group.id || '');
  let contestPatch = {};
  if (ctx?.query?.contest) {
    const contest = await resolveContestByToken(groupId, ctx.query.contest);
    if (contest) {
      contestPatch = { contest: String(contest._id || contest.id || '') };
    }
  }
  return renderWithPatchedCtx(renderGroupProblems, ctx, { groupId }, contestPatch);
}

async function renderGroupContestsSlug(ctx) {
  const group = await resolveGroupByToken(ctx.params.groupName);
  if (!group) throw new Error('group not found');
  return renderWithPatchedCtx(renderGroupContests, ctx, { groupId: String(group._id || group.id || '') });
}

async function renderGroupCustomModuleSlug(ctx) {
  const group = await resolveGroupByToken(ctx.params.groupName);
  if (!group) throw new Error('group not found');
  return renderWithPatchedCtx(renderGroupCustomModule, ctx, { groupId: String(group._id || group.id || '') });
}

async function renderContestHomeSlug(ctx) {
  const { groupId, contestId } = await resolveGroupContestTokens(ctx.params.groupName, ctx.params.contestName);
  return renderWithPatchedCtx(renderGroupContestDetail, ctx, { groupId, contestId }, { tab: 'problems' });
}

async function renderContestRankingSlug(ctx) {
  const { groupId, contestId } = await resolveGroupContestTokens(ctx.params.groupName, ctx.params.contestName);
  return renderWithPatchedCtx(renderGroupContestDetail, ctx, { groupId, contestId }, { tab: 'rank' });
}

async function renderContestStatusSlug(ctx) {
  const { groupId, contestId } = await resolveGroupContestTokens(ctx.params.groupName, ctx.params.contestName);
  return renderWithPatchedCtx(renderGroupContestDetail, ctx, { groupId, contestId }, { tab: 'submissions' });
}

async function renderContestScoringRulesSlug(ctx) {
  const { groupId, contestId } = await resolveGroupContestTokens(ctx.params.groupName, ctx.params.contestName);
  return renderWithPatchedCtx(renderGroupContestDetail, ctx, { groupId, contestId }, { tab: 'scoring-rules' });
}

async function renderContestProblemSlug(ctx) {
  const { groupId, contestId, problem, problemId } = await resolveGroupContestProblemTokens(
    ctx.params.groupName,
    ctx.params.contestName,
    ctx.params.problemName
  );
  const problemToken = preferredProblemToken(problem, contestId);
  state.problemContextCache.set(String(problemId), { groupId, contestId, problemId, problemToken });
  return renderWithPatchedCtx(renderProblemDetail, ctx, { problemId }, { groupId, contestId });
}

async function renderContestProblemSubmitSlug(ctx) {
  const { groupId, contestId, problem, problemId } = await resolveGroupContestProblemTokens(
    ctx.params.groupName,
    ctx.params.contestName,
    ctx.params.problemName
  );
  const problemToken = preferredProblemToken(problem, contestId);
  state.problemContextCache.set(String(problemId), { groupId, contestId, problemId, problemToken });
  const renderer = (problem && problem.code_template === 'theory_question') ? renderProblemTheory : renderProblemEditor;
  return renderWithPatchedCtx(renderer, ctx, { problemId }, { groupId, contestId });
}

async function renderContestProblemRankingSlug(ctx) {
  const { groupId, contestId, problem, problemId } = await resolveGroupContestProblemTokens(
    ctx.params.groupName,
    ctx.params.contestName,
    ctx.params.problemName
  );
  const problemToken = preferredProblemToken(problem, contestId);
  state.problemContextCache.set(String(problemId), { groupId, contestId, problemId, problemToken });
  return renderWithPatchedCtx(renderProblemDetail, ctx, { problemId }, { groupId, contestId, tab: 'rank' });
}

async function renderContestProblemSubmissionSlug(ctx) {
  const { groupId, contestId, problem, problemId } = await resolveGroupContestProblemTokens(
    ctx.params.groupName,
    ctx.params.contestName,
    ctx.params.problemName
  );
  const problemToken = preferredProblemToken(problem, contestId);
  state.problemContextCache.set(String(problemId), { groupId, contestId, problemId, problemToken });
  state.submissionContextCache.set(String(ctx.params.id), { groupId, contestId, problemId, problemToken, submissionId: String(ctx.params.id) });
  return renderWithPatchedCtx(
    renderSubmissionDetail,
    ctx,
    { submissionId: ctx.params.id },
    { groupId, contestId, problemId }
  );
}

async function renderGroupAdminSlug(ctx) {
  const group = await resolveGroupByToken(ctx.params.groupName);
  if (!group) throw new Error('group not found');
  const groupId = String(group._id || group.id || '');
  return renderWithPatchedCtx(renderGroupAdminContests, ctx, { groupId });
}

async function renderGroupAdminSectionSlug(ctx) {
  const group = await resolveGroupByToken(ctx.params.groupName);
  if (!group) throw new Error('group not found');
  const groupId = String(group._id || group.id || '');
  const section = String(ctx.params.section || '').trim().toLowerCase();
  if (section === 'members') return renderWithPatchedCtx(renderGroupAdminMembers, ctx, { groupId });
  if (section === 'settings') return renderWithPatchedCtx(renderGroupAdminSettings, ctx, { groupId });
  if (section === 'ongoing') return renderWithPatchedCtx(renderGroupAdminOngoing, ctx, { groupId });
  if (section === 'problem-bank') return renderWithPatchedCtx(renderGroupAdminProblemBank, ctx, { groupId });
  if (section === 'custom-module') return renderWithPatchedCtx(renderGroupAdminCustomModule, ctx, { groupId });
  return renderWithPatchedCtx(renderGroupAdminContests, ctx, { groupId });
}

async function renderGroupAdminCreateContestSlug(ctx) {
  const group = await resolveGroupByToken(ctx.params.groupName);
  if (!group) throw new Error('group not found');
  const groupId = String(group._id || group.id || '');
  return renderWithPatchedCtx(renderGroupAdminContests, ctx, { groupId }, { create: 1 });
}

async function renderGroupAdminContestSlug(ctx) {
  const { groupId, contestId } = await resolveGroupContestTokens(ctx.params.groupName, ctx.params.contestName);
  return renderWithPatchedCtx(renderGroupAdminContestDetail, ctx, { groupId, contestId });
}

async function renderGroupAdminContestProblemsSlug(ctx) {
  const { groupId, contestId } = await resolveGroupContestTokens(ctx.params.groupName, ctx.params.contestName);
  return renderWithPatchedCtx(renderGroupAdminContestDetail, ctx, { groupId, contestId }, { tab: 'problems' });
}

async function renderGroupAdminAddContestProblemSlug(ctx) {
  const { groupId, contestId } = await resolveGroupContestTokens(ctx.params.groupName, ctx.params.contestName);
  return renderWithPatchedCtx(renderGroupAdminContestDetail, ctx, { groupId, contestId }, { tab: 'problems', action: 'add' });
}

async function renderGroupAdminEditContestProblemSlug(ctx) {
  const { groupId, contestId } = await resolveGroupContestTokens(ctx.params.groupName, ctx.params.contestName);
  return renderWithPatchedCtx(renderGroupAdminContestDetail, ctx, { groupId, contestId }, {
    tab: 'problems',
    action: 'edit',
    problemName: ctx.params.problemName
  });
}

async function resolvePublicGroupOrGuard(active) {
  const auth = ensureAuthedUserPage();
  if (auth) return { blocked: true, response: auth };
  if (!isWebsiteAdminLocal()) {
    return {
      blocked: true,
      response: adminGuard(active, '仅站点管理员可访问')
    };
  }
  const publicGroup = await getPublicGroupCached();
  if (!publicGroup) {
    return {
      blocked: true,
      response: adminGuard(active, '未配置公共小组')
    };
  }
  return {
    blocked: false,
    publicGroup,
    groupId: String(publicGroup._id || publicGroup.id || '')
  };
}

async function renderAdminOpenProblems(ctx) {
  const guard = await resolvePublicGroupOrGuard('open-problems');
  if (guard.blocked) return guard.response;
  return renderWithPatchedCtx(renderGroupAdminOngoing, ctx, { groupId: guard.groupId });
}

async function renderAdminOpenContests(ctx) {
  const guard = await resolvePublicGroupOrGuard('open-contests');
  if (guard.blocked) return guard.response;
  return renderWithPatchedCtx(renderGroupAdminContests, ctx, { groupId: guard.groupId });
}

async function renderAdminOpenContestDetail(ctx) {
  const guard = await resolvePublicGroupOrGuard('open-contests');
  if (guard.blocked) return guard.response;
  return renderWithPatchedCtx(
    renderGroupAdminContestDetail,
    ctx,
    { groupId: guard.groupId, contestId: String(ctx.params.contestId || '') }
  );
}

async function renderGlobalStatus(ctx) {
  const q = String(ctx.query.q || '').trim();
  const page = Math.max(1, Number(ctx.query.page || 1));
  const size = Math.max(1, Number(ctx.query.size || 20));
  const data = await api('/api/submissions/global/list', {
    query: { withCount: 1, skip: (page - 1) * size, limit: size, q }
  }).catch((err) => {
    if (err?.status === 401) { navTo('/auth/login', { returnUrl: location.hash.slice(1) || '/status' }); }
    return { list: [], total: 0 };
  });
  const list = Array.isArray(data) ? data : data.list || [];
  const total = Array.isArray(data) ? list.length : Number(data.total || 0);
  const pages = Math.max(1, Math.ceil(total / size));
  const current = Math.min(page, pages);
  const pager = { total, pages, current, size, rows: list };

  const html = shellDefault(
    `<main class="page-main">
      <section class="card section">
        <div class="toolbar">
          <h3 class="section-title">${escapeHtml(total)} 条提交</h3>
          <form id="status-search" style="max-width:260px;width:100%;"><input class="field" name="q" placeholder="搜索提交" value="${escapeHtml(
            ctx.query.q || ''
          )}" /></form>
        </div>
        <div class="table-wrap">
          <table class="table">
            <thead><tr><th>提交ID</th><th>题目</th><th>用户</th><th>时间</th><th>状态</th></tr></thead>
            <tbody>
              ${pager.rows.length > 0 ? pager.rows
                .map(
                  (item) => {
                    const groupRef = item.group || item.group_id || '';
                    const contestRef = item.contest || item.contest_id || '';
                    const problemRef = item.problem || item.problem_id || '';
                  if (problemRef && (problemRef._id || typeof problemRef === 'string')) {
                    const problemId = String(problemRef._id || problemRef);
                    const problemToken = preferredProblemToken(problemRef, item.contest?._id || item.contest_id || '');
                    state.problemContextCache.set(problemId, {
                      groupId: String(item.group?._id || item.group_id || ''),
                      contestId: String(item.contest?._id || item.contest_id || ''),
                      problemId,
                      problemToken
                    });
                    state.submissionContextCache.set(String(item._id), {
                      groupId: String(item.group?._id || item.group_id || ''),
                      contestId: String(item.contest?._id || item.contest_id || ''),
                      problemId,
                      problemToken,
                      submissionId: String(item._id)
                    });
                  }
                    return `<tr>
                    <td><a href="${hashPath(problemSubmissionPath(groupRef, contestRef, problemRef, item._id))}">${escapeHtml(
                        item.ID || item._id
                      )}</a></td>
                    <td>${escapeHtml(item.problem?.title || item.problem?.name || '-')}</td>
                    <td>${escapeHtml(item.user?.nickname || item.user?.email || '-')}</td>
                    <td>${fmtDate(item.create_time)}</td>
                    <td>${statusPill(item.status)}</td>
                  </tr>`;
                  }
                )
                .join('') : '<tr><td colspan="5" class="empty">暂无提交</td></tr>'}
            </tbody>
          </table>
        </div>
        ${renderFrontPager(pager, '/status', { q: ctx.query.q || '' })}
      </section>
    </main>`,
    { top: 'contests' }
  );

  return {
    html,
    bind() {
      const form = app.querySelector('#status-search');
      if (!form) return;
      form.addEventListener('submit', (event) => {
        event.preventDefault();
        navTo('/status', { q: form.q.value.trim(), page: 1, size });
      });
    }
  };
}

async function renderPublicUserProfile(ctx) {
  const userId = String(ctx.params.id || '').trim();
  let user = null;
  if (state.user && (String(state.user._id) === userId || String(state.user.ID) === userId)) {
    user = state.user;
  }
  if (!user && /^[0-9a-fA-F]{24}$/.test(userId)) {
    user = await getUserByObjectId(userId).catch(() => null);
  }
  if (!user) {
    user = await api(`/api/users/${encodeURIComponent(userId)}`).catch(() => null);
  }
  if (!user) {
    return {
      html: shellDefault(
        `<main class="page-main"><section class="card section"><h3 class="section-title">用户不存在</h3></section></main>`,
        { top: 'problems' }
      )
    };
  }
  const html = shellDefault(
    `<main class="page-main">
      <section class="card section">
        <div style="display:flex;align-items:center;gap:12px;">
          <img class="user-avatar" src="${escapeHtml(profileAvatar(user))}" alt="avatar" style="width:48px;height:48px;" />
          <div>
            <h3 class="section-title" style="margin-bottom:6px;">${escapeHtml(user.nickname || user.username || `用户${user.ID || ''}`)}</h3>
            <p class="section-sub">UID: ${escapeHtml(user.ID || user._id)}</p>
          </div>
        </div>
      </section>
    </main>`,
    { top: 'problems' }
  );
  return { html };
}

async function renderUserAgreement() {
  let agreementBody = '';
  try {
    agreementBody = `<article class="user-agreement-content">${await loadUserAgreementHtml()}</article>`;
  } catch (error) {
    agreementBody = `<div class="user-agreement-error">
      <p>${escapeHtml(error?.message || '用户协议暂时无法加载')}</p>
      <button class="btn btn-primary" type="button" data-action="reload-agreement">重新加载</button>
    </div>`;
  }
  const html = shellDefault(
    `<main class="page-main user-agreement-page">
      <section class="card section user-agreement-card">
        <h1 class="user-agreement-title">CANNJudge 用户协议</h1>
        ${agreementBody}
      </section>
    </main>`,
    { top: 'problems' }
  );
  return {
    html,
    bind() {
      document.querySelector('[data-action="reload-agreement"]')?.addEventListener('click', () => location.reload());
    }
  };
}
